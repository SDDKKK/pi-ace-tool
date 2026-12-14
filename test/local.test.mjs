import assert from "node:assert/strict";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import { searchCodebase, enhancePromptOfficial } from "../.tmp-build/api.js";
import { cantoPid } from "../.tmp-build/canto.js";
import { DEFAULT_KEEP_ALIVE_SECS, keepAliveSecs, loadConfig, validateConfig } from "../.tmp-build/config.js";
import { clearLocal, closeLocal, localPath, localStatus } from "../.tmp-build/local.js";
import { indexProject, runSearchContext } from "../.tmp-build/search-context.js";

function fixture(t) {
	const root = mkdtempSync(join(tmpdir(), "ace-canto-"));
	const file = localPath(root);
	assert.ok(!existsSync(file));
	t.after(() => {
		closeLocal();
		rmSync(file, { force: true });
		rmSync(root, { recursive: true });
	});
	return root;
}

const config = { ...loadConfig(), apiMode: "local", baseUrl: "https://invalid.example", token: "unused" };

test("local never resolves an Augment endpoint, even with saved credentials", async t => {
	const fetch = t.mock.method(globalThis, "fetch", async () => { throw new Error("unexpected network"); });
	assert.deepEqual(validateConfig({ ...config, token: "", baseUrl: "" }), []);
	await assert.rejects(searchCodebase(config, "hello", []), /Local mode/);
	await assert.rejects(enhancePromptOfficial(config, "hello"), /Local mode/);
	assert.equal(fetch.mock.callCount(), 0);
});

test("offline hybrid search, incremental changes, deletion and per-project isolation", async t => {
	const root = fixture(t), other = fixture(t);
	const fetch = t.mock.method(globalThis, "fetch", async () => { throw new Error("unexpected network"); });
	const write = (file, text) => writeFileSync(join(root, file), text);
	write(".aceignore", "hidden.py\n");
	write("hidden.py", "secret = 1");
	write(".env.json", "{}\n");
	write("sum.m", "function y=add(a,b)\ny=a+b;\nend\n");
	write("config.py", "def load_config(path): return json.loads(path.read_text())");
	const search = query => runSearchContext({ query }, config, root);
	const first = await search("哪里读取 JSON 配置文件？");
	assert.equal(first.details.files[0], "config.py");
	assert.match(first.text, /config\.py:1-1/);
	assert.doesNotMatch(first.text, /secret = 1|\.env\.json/);
	const next = await search("add");
	assert.equal(next.details.stats.newBlobs, 0);
	assert.equal(next.details.stats.cachedBlobs, first.details.stats.totalBlobs);
	const long = "    a = 1 # 测试\n".repeat(250) + "def shutdown_worker(): pass\n";
	write("config.py", long);
	rmSync(join(root, "sum.m"));
	const changed = await search("shutdown_worker");
	assert.equal(changed.details.stats.deletedFiles, 1);
	assert.ok(changed.details.stats.newBlobs > 1);
	assert.doesNotMatch(changed.text, /sum\.m|def load_config/);
	const db = new DatabaseSync(localPath(root), { readOnly: true });
	try {
		const parts = db.prepare("SELECT body, last FROM chunks WHERE path='config.py' ORDER BY rowid").all();
		assert.equal(parts.map(p => p.body).join(""), long);
		assert.equal(parts.at(-1).last, 251);
		assert.equal(db.prepare("SELECT count(*) n FROM keywords WHERE keywords MATCH 'shutdown'").get().n, 1);
		assert.equal(db.prepare("SELECT count(*) n FROM keywords WHERE keywords MATCH 'add'").get().n, 0);
	} finally { db.close(); }
	writeFileSync(join(other, "b.py"), "x = 1");
	await indexProject(other, config);
	await clearLocal(root);
	assert.equal((await localStatus(root)).chunks, 0);
	assert.equal((await localStatus(other)).chunks, 1);
	assert.ok(!existsSync(join(root, ".gitignore")));
	assert.equal(fetch.mock.callCount(), 0);
});

test("idle expiry resets on activity, never interrupts work and preserves the index", async t => {
	const root = fixture(t);
	writeFileSync(join(root, "sum.py"), "def add(x, y): return x+y");
	assert.equal(DEFAULT_KEEP_ALIVE_SECS, 300);
	assert.equal(keepAliveSecs("15"), 15);
	for (const invalid of [0, -1, 2.5, "5ms", 2147484]) assert.equal(keepAliveSecs(invalid), undefined);
	const local = { ...config, localKeepAliveSecs: 300 };
	t.mock.timers.enable({ apis: ["setTimeout"] });
	assert.equal(cantoPid(), undefined);
	await indexProject(root, local);
	const pid = cantoPid();
	assert.ok(pid);
	t.mock.timers.tick(299_999);
	await runSearchContext({ query: "add" }, local, root, message => {
		if (message.startsWith("Scanning")) t.mock.timers.tick(300_001);
	});
	assert.equal(cantoPid(), pid);
	t.mock.timers.tick(299_999);
	assert.equal(cantoPid(), pid);
	assert.equal((await localStatus(root)).chunks, 1);
	t.mock.timers.tick(1);
	assert.equal(cantoPid(), undefined);
	const next = await runSearchContext({ query: "add" }, local, root);
	assert.equal(next.details.stats.cachedBlobs, 1);
	assert.ok(cantoPid() && cantoPid() !== pid);
});

test("cancellation rolls back a partial reindex; the next search succeeds", async t => {
	const root = fixture(t);
	writeFileSync(join(root, "demo.py"), "original = 1");
	await indexProject(root, config);
	writeFileSync(join(root, "demo.py"), "modified = 123");
	const controller = new AbortController();
	await assert.rejects(indexProject(root, config, s => {
		if (s.startsWith("Processed")) controller.abort();
	}, controller.signal), { name: "AbortError" });
	const next = await runSearchContext({ query: "modified" }, config, root);
	assert.equal(next.details.stats.newBlobs, 1);
	assert.match(next.text, /modified = 123/);
});
