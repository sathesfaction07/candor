/**
 * Tests for the extension's scripts exactly as the browser gets them. Each file is loaded into a
 * fresh `vm` context with small stand-ins for `chrome`, `fetch` and the service.
 *
 *     cd extension && npm test
 */

const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const EXT = path.join(__dirname, "..");
const TTL_MS = 15 * 60 * 1000;
const read = (file) => fs.readFileSync(path.join(EXT, file), "utf8");
const manifest = JSON.parse(read("manifest.json"));

// Values made inside the `vm` context have other prototypes, which deepStrictEqual minds.
const plain = (value) => (value === undefined ? undefined : JSON.parse(JSON.stringify(value)));
const reply = (status, data) => async () => ({ ok: status < 400, status, json: async () => data });
const offline = async () => { throw new Error("offline"); };

function storageArea() {
    const items = new Map();
    return {
        items,
        async set(obj) { for (const [k, v] of Object.entries(obj)) items.set(k, plain(v)); },
        async get(key) {
            if (key === null) return Object.fromEntries(items);
            return items.has(key) ? { [key]: items.get(key) } : {};
        },
        async remove(keys) { for (const k of [].concat(keys)) items.delete(k); },
    };
}

/** `service.next` answers the next calls; `service.sent` holds what was sent. */
function loadWorker(first) {
    const listeners = [];
    const service = { next: first, sent: [] };
    const fetch = (url, options) => {
        service.sent.push([options.method, url.replace("http://127.0.0.1:8000", ""), options.body && JSON.parse(options.body)]);
        return service.next(url);
    };
    const chrome = {
        runtime: { onMessage: { addListener: (fn) => listeners.push(fn) } },
        storage: { local: storageArea() },
    };
    const context = { chrome, fetch, console, AbortSignal };
    vm.createContext(context);
    vm.runInContext(read("src/background/service-worker.js"), context);
    const send = (type, payload) => new Promise((resolve) => listeners[0]({ type, payload }, null, (r) => resolve(plain(r))));
    return { service, items: chrome.storage.local.items, send };
}

const ANSWER = { answered: true, text: "less than 3 years old", follow_up: false, answer_id: "a-1", citations: [] };
const REFUSAL = { answered: false, follow_up: false, gap_id: "g-1", closest: null };

test("Chrome can install it: every file the manifest names exists", () => {
    const named = [
        manifest.background.service_worker,
        manifest.action.default_popup,
        ...Object.values(manifest.icons),
        ...Object.values(manifest.action.default_icon),
    ];
    for (const file of named) assert.ok(fs.existsSync(path.join(EXT, file)), `${file} is missing`);
});

test("it asks for no more access than it uses", () => {
    assert.deepStrictEqual(manifest.permissions, ["storage"]);
    assert.strictEqual(manifest.content_scripts, undefined, "it must not read the pages you visit");
    const base = read("src/background/service-worker.js").match(/const API_BASE = "([^"]+)"/)[1];
    assert.deepStrictEqual(manifest.host_permissions, [`${base}/*`]);
    assert.doesNotMatch(read("src/popup/popup.html"), /https?:/, "the popup loads nothing from the internet");
    assert.doesNotMatch(read("src/popup/popup.js"), /innerHTML/, "answers are shown as text, never as code");
});

test("every element the popup's script looks for is on its page", () => {
    const ids = [...read("src/popup/popup.js").matchAll(/\$\("([^"]+)"\)/g)].map((m) => m[1]);
    for (const id of ids) assert.match(read("src/popup/popup.html"), new RegExp(`id="${id}"`), id);
});

test("a question goes out with its region and the question before it", async () => {
    const { service, send } = loadWorker(reply(200, ANSWER));
    assert.deepStrictEqual(await send("ASK", { query: " How old? ", region: "US", before: "Test reports?" }), { data: ANSWER });
    assert.deepStrictEqual(service.sent, [["POST", "/api/query", { query: "How old?", region: "US", before: "Test reports?" }]]);
});

test("without the service, the last answer for the SAME region is used and marked", async () => {
    const { service, send } = loadWorker(reply(200, ANSWER));
    await send("ASK", { query: "How  old?", region: "US" });
    service.next = offline;
    assert.deepStrictEqual(await send("ASK", { query: " how old? ", region: "US" }), { data: ANSWER, fromCache: true });
    assert.match((await send("ASK", { query: "how old?", region: "DE" })).error, /Is it running/);
});

test("a refusal and the answer to a follow-up are not kept as answers", async () => {
    const { service, send } = loadWorker(reply(200, REFUSAL));
    await send("ASK", { query: "q", region: "US" });
    service.next = reply(200, { ...ANSWER, follow_up: true });
    await send("ASK", { query: "and then?", region: "US" });
    service.next = offline;
    for (const query of ["q", "and then?"]) assert.ok((await send("ASK", { query, region: "US" })).error);
});

test("old answers are not used, and are removed", async () => {
    const { service, send, items } = loadWorker(offline);
    const old = { data: ANSWER, timestamp: Date.now() - TTL_MS - 1000 };
    items.set("cache:US:q", old);
    items.set("something else", 1);
    assert.match((await send("ASK", { query: "q", region: "US" })).error, /Is it running/);
    service.next = reply(200, ANSWER);
    await send("ASK", { query: "new", region: "US" });
    assert.deepStrictEqual([...items.keys()], ["something else", "cache:US:new"]);
});

test("the person who asked hears it when the expert has answered", async () => {
    const { service, send } = loadWorker(reply(200, REFUSAL));
    await send("ASK", { query: "Which lab?", region: "US" });
    service.next = reply(200, { status: "open", answer: null });
    assert.deepStrictEqual((await send("WAITING")).data, [{ gapId: "g-1", query: "Which lab?" }]);
    service.next = reply(200, { status: "indexed", answer: "The Pune lab." });
    const answered = [{ gapId: "g-1", query: "Which lab?", answer: "The Pune lab." }];
    assert.deepStrictEqual((await send("WAITING")).data, answered);
    // It stays there without the service, until the person has seen it.
    service.next = offline;
    assert.deepStrictEqual((await send("WAITING")).data, answered);
    await send("FORGET", { gapId: "g-1" });
    assert.deepStrictEqual((await send("WAITING")).data, []);
});

test("a question is kept while the service is off, and dropped if the service doesn't know it", async () => {
    const { service, send } = loadWorker(reply(200, REFUSAL));
    await send("ASK", { query: "Which lab?", region: "US" });
    service.next = offline;
    assert.strictEqual((await send("WAITING")).data.length, 1);
    service.next = reply(404, { error: "Gap not found" });
    assert.strictEqual((await send("WAITING")).data.length, 0);
});

test("an answer that didn't help goes to the expert, and the person can follow it", async () => {
    const { service, send } = loadWorker(reply(200, { gap_id: "g-2" }));
    await send("DID_NOT_HELP", { answerId: "a-1", query: "How old?", note: "that's for toys" });
    assert.deepStrictEqual(service.sent, [["POST", "/api/answers/a-1/not-helpful", { note: "that's for toys" }]]);
    service.next = reply(200, { status: "open", answer: null });
    assert.deepStrictEqual((await send("WAITING")).data, [{ gapId: "g-2", query: "How old?" }]);
});

test("nothing is called done unless the service did it", async () => {
    const { service, send } = loadWorker(reply(200, REFUSAL));
    await send("ASK", { query: "q", region: "US" });
    service.next = reply(404, { error: "Answer not found" });
    assert.deepStrictEqual(await send("DID_NOT_HELP", { answerId: "x", query: "q" }), { error: "Answer not found" });
    service.next = offline;
    assert.match((await send("FOUND_IT", { gapId: "g-1" })).error, /Is it running/);
    assert.strictEqual((await send("WAITING")).data.length, 1);
    service.next = reply(200, { status: "withdrawn" });
    await send("FOUND_IT", { gapId: "g-1" });
    assert.strictEqual((await send("WAITING")).data.length, 0);
});

test("every message gets an answer, also the ones that make no sense", async () => {
    const { send, service } = loadWorker(reply(200, ANSWER));
    assert.deepStrictEqual(await send("SOMETHING_ELSE"), { error: "Unknown message" });
    assert.deepStrictEqual(await send("ASK"), { error: "Type a question first." });
    service.next = async () => ({ ok: false, status: 500, json: async () => { throw new SyntaxError("not JSON"); } });
    assert.deepStrictEqual(await send("ASK", { query: "q" }), { error: "The service answered 500" });
});
