export async function request(url, data, signal) {
  const res = await fetch("/api/" + url, {
    signal,
    ...(data
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        }
      : {}),
  });
  if (!res.ok) {
    const detail = (await res.json().catch(() => ({}))).detail;
    throw Error(
      typeof detail === "string"
        ? detail
        : [502, 503, 504].includes(res.status)
          ? "RepoMind is temporarily unavailable (" + res.status + "). Wait a moment, refresh and retry."
          : "Request failed (" + res.status + ").",
    );
  }
  return res;
}
export async function get(path, data) {
  return (await request(path, data)).json();
}
export async function consume(body, emit) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  while (true) {
    const { value, done } = await reader.read();
    pending += value || "";
    const lines = pending.split("\n");
    pending = lines.pop();
    if (done) lines.push(pending);
    for (const line of lines) {
      if (!line.trim()) continue;
      const event = JSON.parse(line);
      emit(event);
      if (event.type === "done") return;
    }
    if (done)
      throw Error("Stream disconnected. The response may be incomplete.");
  }
}

export function selectRepository(repos, preferred) {
  return Object.hasOwn(repos, preferred) ? preferred : Object.keys(repos)[0] || "";
}

export function quickActions(repo, info) {
  const actions = [
    ["Project overview", "What does this project do?", "overview"],
    ["Source explorer", "Browse indexed files", "files"],
  ];
  if (repo === "pallets/click") {
    actions.push(["Find a definition", "Where is the parse_args function defined?", "ask"]);
  } else if (info?.extensions?.[".html"]) {
    actions.push(["HTML pages", "Explore the site pages", "html"]);
  } else {
    actions.push(["Project history", "Review previous questions", "history"]);
  }
  return actions;
}

// All answers, including local ones, are produced by the same backend router.
export function sendQuestion(repo, question, gemini, signal, context = {}) {
  return request("chat", { repo, question, gemini, ...context }, signal);
}

export function capabilities(health) {
  const evaluation = health.evaluation === true;
  const workflows = health.workflows === true;
  return { ...health, evaluation, workflows,
    needsRestart: !(health.release >= 37) || !health.grounding || !health.guardrails || !health.routing_version || !evaluation || !workflows || !health.branches };
}

export function evidenceLabel(report) {
  if (!report) return "";
  const count = report.claims.length;
  if (!count) return "No statements could be checked";
  if (report.review_level === "unverified") return "Wording differs · Check cited sources";
  if (report.review_level === "priority") return "Review suggested · Check evidence details";
  const prefix = report.needs_review ? "Review suggested" : "Wording matches";
  return prefix + " · " + report.matched + " of " + count + " statements matched";
}

export function semanticLabel(report) {
  return ({
    completed: "Semantic review ran locally. Check each result against its cited source.",
    skipped: "No statements qualified for semantic review.",
    disabled: "Wording checks only. No local inference model is configured.",
    unavailable: "The local inference model could not run. Only wording checks are available.",
  })[report?.nli] || "Wording checks only.";
}
