import type { DatabaseSync } from "node:sqlite";
import { canto } from "./canto.js";

// Split camelCase and snake_case. Add adjacent Han pairs so a short Chinese
// query can match part of a longer comment with SQLite's unicode61 tokenizer.
export function terms(text: string): string[] {
	const words = text.replace(/([a-z0-9])([A-Z])/g, "$1 $2").match(/[a-zA-Z0-9]+|\p{Script=Han}+/gu) ?? [];
	return words.flatMap(word => {
		if (!/^\p{Script=Han}/u.test(word)) return [word.toLowerCase()];
		const chars = Array.from(word);
		return chars.length < 3 ? [word] : chars.slice(1).map((c, i) => chars[i] + c);
	});
}

interface Hit {
	path: string;
	line: number;
	last: number;
	body: string;
}

function floats(bytes: Uint8Array): Float32Array {
	if (bytes.byteLength !== 4096) throw new Error("Expected a 1024-dimensional Canto vector");
	return new Float32Array(bytes.buffer, bytes.byteOffset, 1024);
}

export async function rank(db: DatabaseSync, query: string, signal: AbortSignal): Promise<Hit[]> {
	const q = floats(Buffer.from(await canto<string>({ op: "query", query }, signal), "base64"));
	const dense = new Map<number, number>();
	for (const row of db.prepare("SELECT rowid, vector FROM chunks").iterate()) {
		const v = floats(row.vector as Uint8Array);
		let score = 0;
		for (let i = 0; i < q.length; i++) score += q[i] * v[i];
		dense.set(Number(row.rowid), score);
	}
	const expression = [...new Set(terms(query))].slice(0, 32).map(t => `"${t}"`).join(" OR ");
	const lexical = expression ? db.prepare("SELECT rowid FROM keywords WHERE keywords MATCH ? ORDER BY rank LIMIT 30")
		.all(expression).map(row => Number(row.rowid)) : [];
	const semantic = [...dense.keys()].sort((a, b) => dense.get(b)! - dense.get(a)!).slice(0, 30);

	// Fuse ranks, not raw BM25 and cosine scores. Keep six candidates together
	// so Canto can compare them in one pass without excessive truncation.
	const fused = new Map<number, number>();
	for (const list of [lexical, semantic]) {
		list.forEach((id, i) => fused.set(id, (fused.get(id) ?? 0) + 1 / (61 + i)));
	}
	const ids = [...fused.keys()].sort((a, b) => fused.get(b)! - fused.get(a)!).slice(0, 6);
	const get = db.prepare("SELECT path, line, last, body FROM chunks WHERE rowid=?");
	const hits = ids.map(id => {
		const row = get.get(id)!;
		return { path: String(row.path), line: Number(row.line), last: Number(row.last), body: String(row.body) };
	});
	if (hits.length < 2) return hits;
	const scores = await canto<number[]>({
		op: "rerank", query, docs: hits.map(h => `# file: ${h.path.slice(-96)}\n${h.body}`),
		scores: ids.map(id => dense.get(id)),
	}, signal);
	if (scores.length !== hits.length || !scores.every(Number.isFinite)) throw new Error("Invalid Canto ranking");
	return hits.map((hit, i) => ({ hit, score: scores[i] })).sort((a, b) => b.score - a.score).slice(0, 5).map(r => r.hit);
}
