const $ = (id) => document.getElementById(id);

let topic = null; // the question that a follow-up like "and how often?" points back to
let shown = null; // what the service said last

$("ask").addEventListener("submit", (e) => { e.preventDefault(); ask(); });
$("query").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); }
});
$("region").addEventListener("change", () => { topic = null; keep(); hideResult(); });
$("not-helpful").addEventListener("click", () => { $("note-box").hidden = false; $("note").focus(); });
$("send-note").addEventListener("click", didNotHelp);
$("found-it").addEventListener("click", foundIt);

start();

async function start() {
    // Chrome closes the popup at every click outside it, so the topic is kept until Chrome closes.
    // The region is kept for good: a person mostly works for the same one.
    const { conversation = {} } = await chrome.storage.session.get("conversation");
    const { region: usual } = await chrome.storage.local.get("region");
    showWaiting();
    const { data, error } = await send("REGIONS");
    if (error) return showError(error);
    // The first time, the person chooses: a wrong guess here means another country's rules.
    const choose = data.regions.length > 1 && !data.regions.includes(usual) ? [new Option("Choose…", "")] : [];
    $("region").replaceChildren(...choose, ...data.regions.map((r) => new Option(r, r)));
    $("region-box").hidden = !data.regions.length;
    if (data.regions.includes(usual)) $("region").value = usual;
    if ($("region").value === conversation.region) topic = conversation.topic ?? null;
}

async function send(type, payload) {
    try {
        return (await chrome.runtime.sendMessage({ type, payload })) ?? { error: "No answer" };
    } catch (e) {
        return { error: e.message };
    }
}

async function keep() {
    const region = $("region").value;
    await chrome.storage.session.set({ conversation: { region, topic } });
    await chrome.storage.local.set({ region });
}

function hideResult() {
    for (const id of ["result", "error", "note-box"]) $(id).hidden = true;
    $("thanks").textContent = "";
}

function showError(text) {
    $("error").textContent = text;
    $("error").hidden = false;
}

async function ask() {
    const query = $("query").value.trim();
    if (!query || $("submit").disabled) return;
    hideResult();
    if ($("region").options.length && !$("region").value) return showError("Choose whose rules apply first.");
    $("submit").disabled = true;
    $("submit").textContent = "Looking…";
    if (!$("region").options.length) await start(); // the service may have been started since
    $("error").hidden = true;
    const { data, error, fromCache } = await send("ASK", { query, region: $("region").value, before: topic });
    $("submit").disabled = false;
    $("submit").textContent = "Ask";
    if (error) return showError(error);

    shown = { ...data, query };
    if (!data.follow_up) topic = query;
    keep();
    show(data, fromCache);
    if (!data.answered) showWaiting();
}

function show(data, fromCache) {
    const source = data.answered ? data.citations[0] : data.closest;
    $("card").className = `card ${data.answered ? "answers" : "asks"}`;
    $("verdict").textContent = !data.answered
        ? "I'm not sure, so I've asked the expert."
        : source?.from_expert ? "An expert answered this" : "From your documents";
    $("closest-label").hidden = data.answered || !source;
    $("words").textContent = data.answered ? data.text : source?.quoted_span ?? "";
    $("source").textContent = (source ? where(source) : "")
        + (fromCache ? " The service isn't running. This is the answer from a few minutes ago." : "");
    $("not-helpful").hidden = !data.answered || Boolean(fromCache);
    $("found-it").hidden = data.answered || !source;
    $("note").value = "";
    $("result").hidden = false;
}

function where(source) {
    if (source.from_expert) return "Source: an expert's answer to an earlier question.";
    const page = source.page ? `, page ${source.page}` : "";
    const section = source.section ? `, “${source.section.split(" > ").pop()}”` : "";
    return `Source: ${source.doc_id}${page}${section}.`;
}

async function didNotHelp() {
    const { error } = await send("DID_NOT_HELP", { answerId: shown.answer_id, query: shown.query, note: $("note").value.trim() });
    if (error) { $("thanks").textContent = `Not sent: ${error}`; return; }
    hideResult();
    $("thanks").textContent = "The expert has your question.";
    showWaiting();
}

async function foundIt() {
    const { error } = await send("FOUND_IT", { gapId: shown.gap_id });
    if (error) { $("thanks").textContent = `Not saved: ${error}`; return; }
    $("found-it").hidden = true;
    $("verdict").textContent = "Good. The expert won't be asked.";
    $("closest-label").hidden = true;
    showWaiting();
}

async function showWaiting() {
    const { data = [] } = await send("WAITING");
    $("waiting").hidden = !data.length;
    $("questions").replaceChildren(...data.map((q) => {
        const row = document.createElement("div");
        row.className = "question";
        const line = (text, className) => {
            const p = document.createElement("p");
            p.textContent = text; // never as HTML: an expert's answer is text, not code
            p.className = className;
            row.append(p);
        };
        line(q.query, "");
        line(q.answer ? `The expert says: ${q.answer}` : "Waiting for the expert.", q.answer ? "words" : "soft");
        if (q.answer) {
            const button = document.createElement("button");
            button.textContent = "Got it";
            button.addEventListener("click", async () => { await send("FORGET", { gapId: q.gapId }); showWaiting(); });
            row.append(button);
        }
        return row;
    }));
}
