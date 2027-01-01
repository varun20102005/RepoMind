import test from "node:test";
import assert from "node:assert/strict";
import { request, semanticLabel, evidenceLabel, capabilities, consume, quickActions, selectRepository, sendQuestion } from "./api.js";
function body(s) {
  return new ReadableStream({
    start(c) {
      for (const n of new TextEncoder().encode(s)) c.enqueue(Uint8Array.of(n));
      c.close();
    },
  });
}
test("reads split multibyte text and trailing event", async () => {
  const events = [];
  await consume(body('{"type":"text","text":"✓"}\n{"type":"done"}'), (e) =>
    events.push(e),
  );
  assert.equal(events[0].text, "✓");
  assert.equal(events[1].type, "done");
});
test("detects interruption", async () => {
  await assert.rejects(
    consume(body('{"type":"start"}\n'), () => {}),
    /disconnected/,
  );
});

test("a saved repository must still exist", () => {
  const repos = { a: {}, b: {} };
  assert.equal(selectRepository(repos, "b"), "b");
  assert.equal(selectRepository(repos, "missing"), "a");
  assert.equal(selectRepository({}, "gone"), "");
});
test("switching repositories changes the suggested actions", () => {
  const site = quickActions("me/site", { extensions: { ".html": 7 } });
  assert.equal(site[0][1], "What does this project do?");
  assert.equal(site[2][2], "html");
  assert.equal(quickActions("pallets/click", {})[2][2], "ask");
  assert.equal(quickActions("org/lib", {})[2][2], "history");
});

test("all question types reach chat unchanged without client-side answers", async t => {
  const fetch = t.mock.method(globalThis, "fetch", async () => new Response("ok"));
  for (const question of ["What database is used?", "Which frameworks are used?", "What dependencies are required?", "Does this repository use React?", "Is this a full-stack project?", "What programming languages are used?", "/file solution.html", "/overview"]) {
    await sendQuestion("me/site", question, true);
    const [path, options] = fetch.mock.calls.at(-1).arguments;
    assert.equal(path, "/api/chat");
    assert.deepEqual(JSON.parse(options.body), {repo:"me/site", question, gemini:true});
  }
  assert.equal(fetch.mock.calls.length, 8);
});

test("routing alone does not advertise evaluation or workflows", () => {
  const partial = capabilities({ routing_version: 2 });
  assert.equal(partial.evaluation, false);
  assert.equal(partial.workflows, false);
  assert.equal(partial.needsRestart, true);
  const current = capabilities({ routing_version: 2, evaluation: true, workflows: true, branches: true, guardrails: true, grounding: true, release: 37 });
  assert.equal(current.needsRestart, false);
  assert.equal(current.evaluation, true);
  assert.equal(current.workflows, true);
});

test("grounding distinguishes legacy answers, partial checks and wording matches", () => {
  assert.equal(evidenceLabel(null), "");
  assert.match(evidenceLabel({claims: []}), /No statements/);
  const data = {claims: [{}, {}], matched: 1, needs_review: true};
  assert.match(evidenceLabel(data), /Review suggested .*1 of 2/);
  assert.match(evidenceLabel({...data, matched: 2, needs_review: false}), /Wording matches/);
});

test("semantic review status distinguishes a missing model from a completed run", () => {
  assert.match(semanticLabel({nli:"completed"}), /ran locally/);
  assert.match(semanticLabel({nli:"unavailable"}), /could not run/);
  assert.match(semanticLabel(null), /Wording checks only/);
});

test("uncertain wording stays distinct from a citation problem", () => {
  const report = {claims: [{}], matched: 0, needs_review: true};
  assert.match(evidenceLabel({...report, review_level: "unverified"}), /Check cited sources/);
  assert.match(evidenceLabel({...report, review_level: "priority"}), /Review suggested/);
});

test("gateway failures offer a retry without local server instructions", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response("Gateway error", { status: 502 }));
  await assert.rejects(request("jobs/example"), /temporarily unavailable .*502.*retry/);
});
