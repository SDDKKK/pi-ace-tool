import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, realpathSync } from "node:fs";
import { homedir } from "node:os";
import path from "node:path";
import type { IndexStats } from "./cache.js";
import { canto, cantoDir, cantoPid, closeCanto } from "./canto.js";
import { processFileContent } from "./chunker.js";
import type { AceToolConfig } from "./config.js";
import { collectFileCandidates } from "./scanner.js";
import { rank, terms } from "./rank.js";

const cache = path.join(homedir(), ".cache/pi-ace-tool");

export function localPath(root: string): string {
	const key = createHash("sha256").update(realpathSync(root)).digest("hex");
	return path.join(cache, `${key}.sqlite3`);
}

interface Chunk {
	line: number;
	end: number;
	body: string;
	vector: string;
}

export async function localStatus(root: string) {
	const file = localPath(root);
	if (!existsSync(file)) return { files: 0, chunks: 0 };
	const { DatabaseSync } = await import("node:sqlite");
	const db = new DatabaseSync(file, { readOnly: true });
	try {
		const row = db.prepare("SELECT count(DISTINCT path) AS files, count(*) AS chunks FROM chunks").get();
		return { files: Number(row?.files), chunks: Number(row?.chunks) };
	} finally { db.close(); }
}

// Serialize operations across background indexing, commands and parallel tool calls.
let lifetime = new AbortController();
let idleTimer: NodeJS.Timeout | undefined;
export function closeLocal(): void {
	clearTimeout(idleTimer);
	lifetime.abort();
	closeCanto();
	lifetime = new AbortController();
}

let pending = Promise.resolve();
function serial<T>(run: () => Promise<T>, keepAliveSecs?: number): Promise<T> {
	const task = pending.then(async () => {
		if (keepAliveSecs === undefined) return run(); // Cache maintenance doesn't use the model.
		// Cover the entire operation, including gaps between encoding batches and reranking.
		clearTimeout(idleTimer);
		try {
			return await run();
		} finally {
			if (cantoPid() !== undefined) idleTimer = setTimeout(closeCanto, keepAliveSecs * 1000).unref();
		}
	});
	pending = task.then(() => {}, () => {});
	return task;
}

export function clearLocal(root: string) {
	return serial(async () => {
		const file = localPath(root);
		if (!existsSync(file)) return;
		const { DatabaseSync } = await import("node:sqlite");
		const db = new DatabaseSync(file);
		try { db.exec("DELETE FROM chunks; VACUUM"); } finally { db.close(); }
	});
}

export function indexLocal(root: string, config: AceToolConfig, progress?: (s: string) => void, parent?: AbortSignal, query?: string) {
	const signal = parent ? AbortSignal.any([parent, lifetime.signal]) : lifetime.signal;
	return serial(async () => {
		signal.throwIfAborted();
		progress?.("Scanning project files locally...");
		const files = await collectFileCandidates(root, {
			maxFileBytes: config.maxFileBytes,
			alwaysExclude: /^(?:\.trellis|\.pi|\.git|\.npmrc|\.yarnrc|\.env(?:\..*)?)$/i,
		});
		const fingerprint = createHash("sha256").update("fts5-v1").update(readFileSync(path.join(cantoDir, "main.py")))
			.update(readFileSync(new URL("./canto.py", import.meta.url))).digest("hex");
		const { DatabaseSync } = await import("node:sqlite");
		mkdirSync(cache, { recursive: true, mode: 0o700 });
		const db = new DatabaseSync(localPath(root));
		try {
			db.exec(`PRAGMA busy_timeout=1500;
				CREATE TABLE IF NOT EXISTS chunks(
					path TEXT NOT NULL, stamp TEXT NOT NULL, line INTEGER, last INTEGER,
					body TEXT NOT NULL, vector BLOB NOT NULL CHECK(length(vector)=4096));
				CREATE INDEX IF NOT EXISTS by_path ON chunks(path);
				CREATE VIRTUAL TABLE IF NOT EXISTS keywords USING fts5(tokens);
				CREATE TRIGGER IF NOT EXISTS remove_terms AFTER DELETE ON chunks BEGIN
					DELETE FROM keywords WHERE rowid=old.rowid;
				END;
				BEGIN IMMEDIATE`);
			const old = new Map(db.prepare("SELECT path, stamp, count(*) n FROM chunks GROUP BY path").all()
				.map(row => [String(row.path), row]));
			const remove = db.prepare("DELETE FROM chunks WHERE path=?");
			const insert = db.prepare("INSERT INTO chunks VALUES(?,?,?,?,?,?)");
			const addTerms = db.prepare("INSERT INTO keywords(rowid, tokens) VALUES(?,?)");
			const stats: IndexStats = { totalBlobs: 0, newBlobs: 0, cachedBlobs: 0, files: 0,
				processedFiles: 0, skippedFiles: 0, deletedFiles: 0, failedBatches: 0 };
			progress?.(`Found ${files.length} files. Indexing locally with Canto...`);
			for (const file of files) {
				signal.throwIfAborted();
				const name = file.relativePath;
				const previous = old.get(name);
				const stamp = `${fingerprint}:${file.size}:${file.mtimeNs}:${file.ctimeNs}`;
				if (file.mtimeNs && previous?.stamp === stamp) {
					stats.cachedBlobs += Number(previous.n);
				} else {
					// Read the whole file once; Canto splits by tokens, not by upload batch size.
					const data = await processFileContent(file.absolutePath, name, Number.MAX_SAFE_INTEGER, config.maxFileBytes);
					const text = data?.blobs[0]?.content.replace(/\r\n?/g, "\n");
					const parts = text?.trim() ? await canto<Chunk[]>({ op: "documents", path: name, text }, signal) : [];
					remove.run(name);
					for (const part of parts) {
						const row = insert.run(name, stamp, part.line, part.end, part.body, Buffer.from(part.vector, "base64"));
						addTerms.run(row.lastInsertRowid, terms(`${name}\n${part.body}`).join(" "));
					}
					stats.newBlobs += parts.length;
					if (!parts.length) stats.skippedFiles++;
				}
				old.delete(name);
				stats.processedFiles++;
				if (stats.processedFiles % 10 === 0 || stats.processedFiles === files.length) {
					progress?.(`Processed ${stats.processedFiles}/${files.length} files locally (${stats.newBlobs} new chunks)`);
				}
			}
			for (const name of old.keys()) remove.run(name);
			stats.deletedFiles = old.size;
			stats.files = files.length - stats.skippedFiles;
			stats.totalBlobs = stats.newBlobs + stats.cachedBlobs;
			signal.throwIfAborted();
			db.exec("COMMIT");
			if (!query || !stats.totalBlobs) return { stats, partial: false, hits: [] };
			progress?.(`Searching ${stats.totalBlobs} chunks locally (Canto + BM25 + rerank)...`);
			db.exec("BEGIN"); // Keep one read snapshot through candidate selection.
			const hits = await rank(db, query, signal);
			return { stats, partial: false, hits };
		} finally {
			// SQLite rolls back pending changes on close if the model failed or was cancelled.
			db.close();
		}
	}, config.localKeepAliveSecs);
}
