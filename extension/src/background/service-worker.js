// Talks to the Candor service for the popup. Chrome stops this script when it is idle, so
// anything that must last is kept in chrome.storage.

const API_BASE = "http://127.0.0.1:8000";
const TTL_MS = 15 * 60 * 1000;
const MOST_QUESTIONS = 20;
const NOT_RUNNING = "Can't reach the Candor service. Is it running on this computer?";

const HANDLERS = { REGIONS: regions, ASK: ask, DID_NOT_HELP: didNotHelp, FOUND_IT: foundIt, WAITING: waiting, FORGET: forget };

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    const handler = HANDLERS[message?.type];
    if (!handler) {
        sendResponse({ error: "Unknown message" });
        return false;
    }
    // Without an answer the popup would wait for ever.
    handler(message.payload ?? {}).then(sendResponse, (e) => sendResponse({ error: String(e) }));
    return true;
});

// Returns {data} for a good answer, {error} for a refusal, and {offline: true} if nobody answered.
async function call(path, body) {
    let resp;
    try {
        resp = await fetch(`${API_BASE}${path}`, {
            method: body ? "POST" : "GET",
            headers: { "Content-Type": "application/json" },
            body: body && JSON.stringify(body),
            signal: AbortSignal.timeout(60_000),
        });
    } catch {
        return { offline: true, error: NOT_RUNNING };
    }
    const data = await resp.json().catch(() => null);
    if (resp.ok && data) return { data };
    return { status: resp.status, error: data?.error ?? `The service answered ${resp.status}` };
}

async function regions() {
    return call("/api/regions");
}

async function ask({ query, region, before }) {
    const text = String(query ?? "").trim();
    if (!text) return { error: "Type a question first." };
    const result = await call("/api/query", { query: text, region: region || null, before: before || null });
    if (result.data) {
        const { answered, follow_up, gap_id } = result.data;
        if (answered && !follow_up) await keepAnswer(region, text, result.data);
        if (!answered) await remember(gap_id, text);
        return { data: result.data };
    }
    if (result.offline) {
        const kept = await keptAnswer(region, text);
        if (kept) return { data: kept, fromCache: true };
    }
    return { error: result.error };
}

async function didNotHelp({ answerId, query, note }) {
    const result = await call(`/api/answers/${encodeURIComponent(answerId)}/not-helpful`, { note: note ?? "" });
    if (!result.data) return { error: result.error };
    await remember(result.data.gap_id, query);
    return { data: result.data };
}

async function foundIt({ gapId }) {
    const result = await call(`/api/gaps/${encodeURIComponent(gapId)}/withdraw`, {});
    if (!result.data) return { error: result.error };
    return forget({ gapId });
}

// The questions that went to an expert, with what became of them.
async function waiting() {
    const kept = await questions();
    const now = await Promise.all(kept.map(async (q) => {
        if (q.answer) return q;
        const { data, status } = await call(`/api/gaps/${encodeURIComponent(q.gapId)}`);
        if (status === 404) return null; // the service has started afresh and doesn't know it
        return data?.answer ? { ...q, answer: data.answer } : q;
    }));
    const left = now.filter(Boolean);
    await chrome.storage.local.set({ questions: left });
    return { data: left };
}

async function questions() {
    return (await chrome.storage.local.get("questions")).questions ?? [];
}

async function remember(gapId, query) {
    const others = (await questions()).filter((q) => q.gapId !== gapId);
    await chrome.storage.local.set({ questions: [{ gapId, query }, ...others].slice(0, MOST_QUESTIONS) });
}

async function forget({ gapId }) {
    await chrome.storage.local.set({ questions: (await questions()).filter((q) => q.gapId !== gapId) });
    return { data: {} };
}

// The region is part of the key: the American answer must not turn up for Germany.
function cacheKey(region, query) {
    return `cache:${region ?? ""}:${query.toLowerCase().replace(/\s+/g, " ").trim()}`;
}

async function keepAnswer(region, query, data) {
    const all = await chrome.storage.local.get(null);
    const old = Object.keys(all).filter((k) => k.startsWith("cache:") && !(Date.now() - all[k].timestamp <= TTL_MS));
    if (old.length) await chrome.storage.local.remove(old);
    await chrome.storage.local.set({ [cacheKey(region, query)]: { data, timestamp: Date.now() } });
}

async function keptAnswer(region, query) {
    const key = cacheKey(region, query);
    const entry = (await chrome.storage.local.get(key))[key];
    return entry && Date.now() - entry.timestamp <= TTL_MS ? entry.data : null;
}
