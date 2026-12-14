import { spawn } from "node:child_process";
import { homedir } from "node:os";
import path from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";

// Never take an executable or module path from the repository being searched.
export const cantoDir = process.env.ACE_TOOL_CANTO_DIR || path.join(homedir(), "projects/service/canto");
const script = fileURLToPath(new URL("./canto.py", import.meta.url));

function start() {
	if (!path.isAbsolute(cantoDir)) throw new Error("ACE_TOOL_CANTO_DIR must be absolute");
	const child = spawn(path.join(cantoDir, ".venv/bin/python"), ["-I", "-B", "-u", script], {
		cwd: cantoDir,
		env: { HOME: homedir(), PATH: process.env.PATH, HF_HUB_OFFLINE: "1", TOKENIZERS_PARALLELISM: "false" },
	});
	const lines = createInterface({ input: child.stdout, crlfDelay: Infinity });
	const worker = { child, replies: lines[Symbol.asyncIterator](), error: "" };
	child.stderr.setEncoding("utf8").on("data", text => { worker.error = (worker.error + text).slice(-2048); });
	const fail = (error: Error) => { worker.error = error.message; lines.close(); };
	child.on("error", fail);
	child.stdin.on("error", fail);
	child.on("close", () => { if (current === worker) current = undefined; });
	return worker;
}

let current: ReturnType<typeof start> | undefined;
let queue = Promise.resolve();
let generation = 0;

export function cantoPid(): number | undefined {
	return current?.child.pid;
}

export function closeCanto(): void {
	generation++;
	current?.child.stdin.end();
	current = undefined;
}

// The MLX loader toggles reranking on the shared model. Serialize all requests.
export function canto<T>(request: object, signal?: AbortSignal): Promise<T> {
	const session = generation;
	const result = queue.then(async (): Promise<T> => {
		signal?.throwIfAborted();
		if (generation !== session) throw new Error("Canto session closed");
		const worker = current ??= start();
		const stop = () => { worker.child.kill(); };
		const timer = setTimeout(stop, 60_000);
		signal?.addEventListener("abort", stop, { once: true });
		try {
			worker.child.stdin.write(JSON.stringify(request) + "\n");
			const reply = await worker.replies.next();
			signal?.throwIfAborted();
			if (reply.done) throw new Error(`Canto stopped (${cantoDir}): ${worker.error || "no response within 60s or process exited"}`);
			const message = JSON.parse(reply.value);
			if (message.error) throw new Error(`Canto: ${message.error}`);
			return message.result;
		} catch (error) {
			if (current === worker) { current = undefined; worker.child.stdin.end(); }
			throw error;
		} finally {
			clearTimeout(timer);
			signal?.removeEventListener("abort", stop);
		}
	});
	queue = result.then(() => {}, () => {});
	return result;
}
