const statusEl = document.getElementById("status");
const transcriptEl = document.getElementById("transcript-box");

let partialLine = null;
let replyLine = null;

export function log(text, cls = "msg-info") {
    const div = document.createElement("div");
    div.className = cls;
    div.textContent = text;
    transcriptEl.appendChild(div);
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

export function setStatus(text) {
    statusEl.textContent = text;
}

export function showPartial(text) {
    if (!text) return;
    if (!partialLine) {
        partialLine = document.createElement("div");
        partialLine.className = "msg-partial";
        transcriptEl.appendChild(partialLine);
    }
    partialLine.textContent = `You: ${text}`;
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

export function commitFinal(text) {
    if (partialLine) { partialLine.remove(); partialLine = null; }
    if (text) log(`You: ${text}`, "msg-user");
}

export function clearPartial() {
    if (partialLine) { partialLine.remove(); partialLine = null; }
}

export function appendReplyChunk(text) {
    if (!replyLine) {
        replyLine = document.createElement("div");
        replyLine.className = "msg-bot";
        replyLine.textContent = "Bot: ";
        transcriptEl.appendChild(replyLine);
    }
    replyLine.textContent += text;
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

export function finalizeReply(text) {
    if (replyLine) { replyLine.remove(); replyLine = null; }
    if (text) log(`Bot: ${text}`, "msg-bot");
}

export function clearReply() {
    if (replyLine) { replyLine.remove(); replyLine = null; }
}
