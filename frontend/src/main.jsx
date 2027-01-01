import React, {
  useState as state,
  useEffect as effect,
  useRef as ref,
} from "react";
import { createRoot } from "react-dom/client";
import Markdown from "react-markdown";
import gfm from "remark-gfm";
import highlight from "rehype-highlight";
import {
  Plus,
  BookOpen,
  ArrowUp,
  FileCode2,
  History,
  PanelLeft,
  Sun,
  Moon,
  Search,
  ChevronRight,
  GitBranch,
  Layers3,
  ChartColumn,
  RefreshCw,
  Copy,
  Check,
  ArrowUpRight,
  Square,
  MessageSquare,
  Terminal,
  Cloud,
  Clock3,
  Database,
  X,
  Code2,
} from "lucide-react";
import "highlight.js/styles/github-dark.css";
import "./style.css";
import { semanticLabel, evidenceLabel, capabilities, get, request, consume, quickActions, selectRepository, sendQuestion } from "./api";

const checks = {
  match: "Words found in a cited passage",
  weak: "Missing terms in cited text",
  order: "Check the order of terms and relationships",
  number: "Check the number or version",
  negation: "Possible conflict in meaning",
  uncited: "Missing citation",
  invalid: "Citation outside the retrieved sources",
  code: "Code block requires manual review",
  unclear: "Too little text to compare",
  limit: "Statement exceeds the check limit",
};

function EvidenceCheck({ report }) {
  if (!report) return null;
  return (
    <details className="evidenceCheck" open={report.needs_review && report.review_level !== "unverified"}>
      <summary>{evidenceLabel(report)}</summary>
      <p>{semanticLabel(report)}</p>
      {report.topic_mismatch && <strong>Check whether this passage answers your question. It shares no key terms with it.</strong>}
      {report.truncated && <strong>Only part of this answer was checked.</strong>}
      <ol>
        {report.claims.map((row, index) => (
          <li key={index}>
            <strong>{checks[row.result] || "Review manually"}</strong>
            {row.semantic && <div><strong>{{
              entailment: "Model suggests support",
              contradiction: "Possible contradiction",
              neutral: "Insufficient semantic evidence",
              limit: "Semantic check skipped due to size",
            }[row.semantic]}</strong></div>}
            {row.claim && <div>{row.claim}{row.shortened ? "..." : ""}</div>}
          </li>
        ))}
      </ol>
    </details>
  );
}

function CopyBlock({ children }) {
  const node = ref(),
    [label, set] = state("Copy");
  async function copy() {
    try {
      await navigator.clipboard.writeText(node.current.innerText);
      set("Copied");
    } catch {
      set("Select to copy");
    }
    setTimeout(() => set("Copy"), 1700);
  }
  return (
    <div className="code">
      <button onClick={copy}>
        {label === "Copied" ? <Check /> : <Copy />}
        {label}
      </button>
      <pre ref={node}>{children}</pre>
    </div>
  );
}
const components = {
  pre: CopyBlock,
  img: () => null,
  a: ({ href, children }) =>
    href?.startsWith("https://") ? (
      <a href={href} target="_blank" rel="noreferrer">
        {children}
      </a>
    ) : (
      <span>{children}</span>
    ),
};
const md = { components, remarkPlugins: [gfm], rehypePlugins: [highlight] };
const url = (repo, extra = {}) =>
  new URLSearchParams({ repo, ...extra }).toString();
const fmt = (n) => n?.toLocaleString() || "0";
const statusText = {
  blocked: "Guardrail triggered",
  success: "Answer complete · citation IDs checked",
  invalid_citations: "Unverified · missing or invalid citations",
  interrupted: "Incomplete answer",
  no_results: "No matching evidence",
  retrieval_only: "Generation failed · local evidence",
  local: "Local excerpts",
  ast: "Code definitions",
  file: "Indexed source",
  file_missing: "File not found",
  file_choices: "Choose a file",
  insufficient_evidence: "Insufficient evidence",
  error: "Request failed",
};
function fence(content) {
  return "~".repeat(Math.max(3, ...(content.slice(0,40000).match(/~+/g)||[]).map(t=>t.length+1)));
}
function Evaluation({ repo, revision }) {
  const [data, setData] = state(null);
  const [error, setError] = state("");
  effect(() => {
    let active = true;
    get("evaluation?" + url(repo)).then(result => {
      if (active) {
        if (result.revision !== revision) setError("Index changed. Reload repositories.");
        else setData(result);
      }
    }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; };
  }, [repo, revision]);
  if (error) return <div role="alert">{error}</div>;
  if (!data) return <p role="status">Reading saved measurements…</p>;
  const pct = n => n == null ? "—" : (100*n).toFixed(1) + "%";
  return <div className="page evaluation">
    <h1>Retrieval quality</h1>
    <p>Saved results for {repo} · {revision.slice(0,8)}</p>
    {data.runs.length ? <>
      <div className="measurement">
        <table><thead><tr><th>Run</th><th>Precision@5</th><th>Recall@5</th><th>MRR@5</th><th>Abstention</th></tr></thead>
        <tbody>{data.runs.map(r => <tr key={r.title}><th>{r.title}</th>
          <td>{pct(r.precision)}</td><td>{pct(r.recall)}</td><td>{r.mrr?.toFixed(3) ?? "—"}</td><td>{pct(r.abstention)}</td>
        </tr>)}</tbody></table>
      </div>
      <p>Recall measures the fraction of labeled files found. Precision uses five slots even when only one file is expected. MRR rewards early matches. Abstention measures empty results on negative cases.</p>
      <small>These examples test retrieval, not generated answer quality. Expand a run to inspect the returned files.</small>
      {data.runs.map(run => <details key={run.title}>
        <summary>{run.title} · {run.cases.length} questions</summary>
        {run.cases.map(c => <div key={c.question} className="case">
          <strong>{c.question}</strong>
          <small>{c.route} · {c.ms} ms</small>
          <div>Expected · {c.expected.join(", ") || "No evidence"}</div>
          <div>Returned · {[...new Set(c.returned)].join(", ") || "No evidence"}</div>
        </div>)}
      </details>)}
    </> : <p>No labeled run matches this repository revision. Add cases and run the evaluation command in the README.</p>}
    {data.architecture && <>
      <h3>Architecture retrieval</h3>
      <p>First request {data.architecture.first_ms} ms · Median of five repeats {data.architecture.warm_median_ms} ms · {data.architecture.hits} sources</p>
      <small>Saved local retrieval test. Generation and network time are excluded.</small>
    </>}
    {data.reviews?.assessed > 0 && <>
      <h3>Answer checks</h3>
      <p>{data.reviews.flagged || 0} of {data.reviews.assessed} checked answers need review.
        {" "}Semantic checks ran on {data.reviews.semantic || 0} answers.</p>
      <small>Open History to inspect the cited evidence for each answer.</small>
    </>}
    <h3>Saved answer statuses</h3>
    <div className="languages">{data.stats.map(s => <span key={s.status}>{s.status} · {s.count}</span>)}</div>
    {!data.stats.length && <small>No saved turns for this revision.</small>}
  </div>;
}

const modeText = {
  gemini: "Gemini", local: "Local", local_fallback: "Local fallback · Gemini unavailable",
  gemini_search: "Gemini search · no evidence", blocked: "Blocked"
};

function RepairPanel({repo,revision}) {
  const [items,setItems] = state(null), [selected,setSelected] = state([]),
    [pending,setPending] = state(false), [error,setError] = state("");
  async function run(approved) {
    setPending(true);
    setError("");
    try {
      const response = await request("repairs",{repo,revision,approved});
      if (!approved.length) {
        setItems((await response.json()).items);
        return;
      }
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = url;
      link.download = "repomind-fixes.zip";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
    } catch (e) {
      setError(e.message);
    } finally {
      setPending(false);
    }
  }
  return <div className="repair">
    <h3>Python formatting fixes</h3>
    <p>Review up to 10 files. Changes trim trailing spaces and normalize the final newline. Only files with unchanged Python syntax trees qualify. Your repository stays unchanged.</p>
    {error && <p role="alert">{error}</p>}
    {!items && <div className="actions"><button disabled={pending} onClick={() => run([])}>Preview fixes</button></div>}
    {items?.length === 0 && <p>No eligible changes in this snapshot.</p>}
    {items?.map(item => <details key={item.token}>
      <summary>{item.file}</summary>
      <pre className="plain">{item.preview}</pre>
      <label><input type="checkbox" disabled={pending} checked={selected.includes(item.token)}
        onChange={e => setSelected(e.target.checked ? [...selected,item.token] : selected.filter(t => t!==item.token))} /> Include this file</label>
    </details>)}
    {!!items?.length && <div className="actions"><button disabled={pending || !selected.length}
      onClick={() => run(selected)}>Approve and download {selected.length} corrected {selected.length === 1 ? "file" : "files"}</button></div>}
  </div>;
}

function App() {
  const [repos, R] = state({}),
    [repo, S] = state(""),
    [history, H] = state([]),
    [earlier, setEarlier] = state([]),
    [more, setMore] = state(false),
    [tip, setTip] = state(null),
    [view, V] = state("ask"),
    [turn, T] = state(null),
    [input, I] = state(""),
    [busy, B] = state(false),
    [cloud, C] = state(false),
    [err, E] = state(""),
    [index, J] = state(""),
    [branch, setBranch] = state(""),
    [stage, G] = state(""),
    [adding, A] = state(false),
    [files, F] = state([]),
    [filter, L] = state(""),
    [file, D] = state(null),
    [dark, theme] = state(localStorage.theme === "dark"),
    [open, O] = state(false),
    [connected, K] = state(false),
    [server, setServer] = state({});
  const control = ref(),
    textarea = ref(),
    dialog = ref(),
    readId = ref(0),
    seq = ref(0),
    info = repos[repo];
  const navigate = (v) => {
    V(v);
    O(false);
    E("");
  };
  function reset() {
    setEarlier([]);
    setTip(null);
    setMore(false);
    T(null);
    I("");
    navigate("ask");
  }
  function select(name) {
    S(name);
    localStorage.repoMindRepo = name;
    C(false);
    D(null);
    F([]);
    H([]);
    L("");
    readId.current++;
    seq.current++;
    reset();
  }
  async function load(preferred) {
    try {
      const [r, health] = await Promise.all([get("repos"), get("health")]);
      const features = capabilities(health);
      setServer(features);
      R(r);
      K(true);
      select(selectRepository(r, preferred || localStorage.repoMindRepo));
      if (features.needsRestart) E("An earlier backend is running. Restart FastAPI and reload this page to enable all features.");
    } catch {
      K(false);
      E("Unable to reach the API. Start backend.studio on port 8001.");
    }
  }
  async function recent() {
    if (!repo) return;
    const id = ++seq.current;
    try {
      const rows = await get("chats?" + url(repo));
      if (seq.current === id) H(rows);
    } catch (e) {
      if (seq.current === id) E(e.message);
    }
  }
  effect(() => {
    load();
  }, []);
  effect(() => {
    recent();
  }, [repo, info]);
  effect(() => {
    localStorage.theme = dark ? "dark" : "light";
  }, [dark]);
  effect(() => {
    if (view !== "files" || !info) return;
    let ok = true;
    get("files?" + url(repo, { revision: info.commit }))
      .then((r) => {
        if (ok) F(r.paths);
      })
      .catch((e) => {
        if (ok) E(e.message);
      });
    return () => {
      ok = false;
    };
  }, [view, repo, info]);
  async function showFile(path) {
    const id = ++readId.current;
    try {
      E("");
      const result = await get(
        "files?" + url(repo, { path, revision: info.commit }),
      );
      if (id === readId.current) D(result);
    } catch (e) {
      if (id === readId.current) E(e.message);
    }
  }
  async function add(e) {
    e.preventDefault();
    A(true);
    G("Queuing…");
    E("");
    try {
      const job = await get("index", { repo: index.trim(), branch: branch.trim() || null });
      for (;;) {
        const current = await get("jobs/" + job.id);
        G(current.stage);
        if (current.state === "failed") throw Error(current.stage);
        if (current.state === "done") break;
        await new Promise((resolve) => setTimeout(resolve, 1100));
      }
      dialog.current.close();
      J("");
      setBranch("");
      G("");
      await load(job.repo);
    } catch (e) {
      G(e.message);
    } finally {
      A(false);
    }
  }
  async function ask(value = input, useCloud = cloud, retry = false) {
    if (!value.trim() || !repo || busy) return;
    const question = value.trim(),
      started = performance.now(),
      abort = new AbortController();
    control.current = abort;
    B(true);
    E("");
    if (!retry) I("");
    const active = tip?.revision === info.commit ? tip : null;
    if (active && active.question === question && useCloud !== (active.mode === "gemini")) {
      retry = true;
    }
    if (!active) {
      setEarlier([]);
      setMore(false);
    } else if (!retry) {
      setEarlier((items) => [...items, active]);
    }
    let first = null, answer = "", saved = {question, answer, sources: [], revision: info.commit};
    T({ question, answer: "", sources: [], status: "Searching…" });
    const update = (data) => {
      saved = { ...saved, ...data };
      T(saved);
    };
    try {
      const res = await sendQuestion(repo, question, useCloud, abort.signal, {
        revision: info.commit, previous_id: active?.id || null,
        chat_id: active?.chat_id || null, previous_version: active?.version || null,
        replace_version: retry,
      });
      await consume(res.body, (e) => {
        if (e.type === "start") update({ revision: e.revision, ...(e.blocked ? {question: "Question withheld"} : {}) });
        if (e.type === "sources")
          update({
            sources: e.items, generating: e.generating, contextUsed: e.context_used,
            route: e.route, expanded: e.expanded,
            reranked: e.reranked,
            graphBackend: e.graph_backend,
            retrieval: e.retrieval_ms,
            intro: e.intro,
            status: "Reading sources…",
          });
        if (e.type === "text") {
          first ??= performance.now() - started;
          answer += e.text;
          update({answer, status: "Streaming…", first});
        }
        if (e.type === "warning") update({ warning: e.message });
        if (e.type === "done") {
          update({ ...e, elapsed: performance.now() - started });
          if (e.id) setTip(saved);
        }
      });
    } catch (e) {
      update({status: "interrupted", warning: abort.signal.aborted ? "Stopped in browser." : e.message});
    } finally {
      if (!saved.id && active) {
        if (!retry) setEarlier((items) => items.slice(0,-1));
        T(active);
        E(saved.warning || "Question was not saved.");
      }
      B(false);
      recent();
    }
  }
  function browseFiles(query = "") {
    readId.current++;
    L(query);
    D(null);
    navigate("files");
  }
  function quickAction(action, question) {
    if (action === "files" || action === "html") browseFiles(action === "html" ? ".html" : "");
    else if (action === "history") navigate("history");
    else ask(question, false);
  }
  const isStack = (!turn?.generating && turn?.route === "stack") || turn?.status === "stack";
  const isFile = turn?.route === "file" || turn?.status?.startsWith("file");
  const isOverview = turn?.question !== "/docs" && ((!turn?.generating && turn?.route === "overview") ||
    (turn?.status === "local" && turn.answer.includes("\n\nIndexed snapshot")));
  const introduction = turn?.intro || (isOverview && turn.answer.split("\n\n")[0]);
  const visible = files.filter((p) =>
    p.toLowerCase().includes(filter.toLowerCase()),
  );
  async function showHistory(h, before) {
    B(true);
    try {
      const rows = await get("chats/" + h.chat_id + "?" + url(repo, before ? {before} : {}));
      setMore(rows.length === 20);
      if (before) return setEarlier((items) => [...rows, ...items]);
      if (!rows.length) throw Error("Chat no longer available.");
      const last = rows.pop();
      last.generating = last.mode === "gemini";
      setEarlier(rows);
      T(last);
      setTip(last);
      I("");
      navigate("ask");
    } catch (e) { E(e.message); }
    finally { B(false); }
  }
  async function editChat(h, remove) {
    const title = remove ? null : window.prompt("Chat name", h.question)?.trim();
    if (remove ? !window.confirm("Delete this entire chat?") : !title) return;
    B(true);
    try {
      await get("chats/" + h.chat_id, {repo, title, delete: remove});
      if (remove && tip?.chat_id === h.chat_id) reset();
      await recent();
    } catch (e) { E(e.message); }
    finally { B(false); }
  }
  const current = ref();
  effect(() => {
    if (turn) current.current?.scrollIntoView({block:"start"});
  }, [turn?.id, turn?.question, view]);
  return (
    <div className={"app " + (dark ? "dark " : "") + (open ? "open" : "")}>
      {open && (
        <button
          className="shade"
          aria-label="Dismiss"
          onClick={() => O(false)}
        />
      )}
      <aside>
        <div className="brand">
          <img src="/mark.svg" />
          RepoMind
          <button
            className="mobile"
            onClick={() => O(false)}
            aria-label="Close menu"
          >
            <X />
          </button>
        </div>
        <button disabled={busy || !repo} className="new" onClick={reset}>
          <Plus />
          New chat
        </button>
        <label className="cap" htmlFor="repo">
          Repository
        </label>
        <select
          id="repo"
          disabled={busy || !repo}
          value={repo}
          onChange={(e) => select(e.target.value)}
        >
          {!repo && <option>No repositories</option>}
          {Object.keys(repos).map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
        <button disabled={busy} onClick={() => dialog.current.showModal()}>
          <Plus />
          Index or refresh
        </button>
        <hr />
        {[
          ["ask", "Ask RepoMind", MessageSquare],
          ["files", "Source explorer", FileCode2],
          ["history", "History", History],
          ...(server.evaluation ? [["evaluation", "Retrieval quality", ChartColumn]] : []),
        ].map(([id, text, Icon]) => (
          <button
            key={id}
            disabled={busy || !repo}
            className={view === id ? "selected" : ""}
            onClick={() => navigate(id)}
          >
            <Icon />
            {text}
          </button>
        ))}
        <div className="cap">Recent chats</div>
        <div className="recent">
          {history.slice(0, 8).map((h) => (
            <button disabled={busy} key={h.id} title={h.question} onClick={() => showHistory(h)}>
              <span>{h.question}</span>
            </button>
          ))}
          {!history.length && <small>Chats will appear here.</small>}
        </div>
        <div className="health">
          <i className={connected ? "on" : ""} />
          {connected ? (server.workspace || "API connected") : "API offline"}
          <button
            disabled={busy}
            title="Reload repositories"
            aria-label="Reload repositories"
            onClick={() => load(repo)}
          >
            <RefreshCw />
          </button>
        </div>
      </aside>
      <main>
        <header>
          <button
            className="mobile"
            aria-label="Open menu"
            onClick={() => O(true)}
          >
            <PanelLeft />
          </button>
          <GitBranch />
          <strong aria-live="polite" title={repo}>{repo || "Workspace"}</strong>
          {info && <code>{info.commit.slice(0, 8)}</code>}
          {info && <button className="fileCount" disabled={busy} onClick={() => browseFiles()}>
            <FileCode2 />{fmt(info.files)} {info.files === 1 ? "file" : "files"}
          </button>}
          <button
            className="theme"
            title="Toggle theme"
            aria-label="Toggle theme"
            onClick={() => theme(!dark)}
          >
            {dark ? <Sun /> : <Moon />}
          </button>
        </header>
        {err && <div role="alert">{err}</div>}
        <section key={repo + view + (turn?.id || turn?.question || "")}>
          {!info ? (
            <div className="welcome">
              <Layers3 />
              <h1>Start with a repository</h1>
              <p>Index a small public GitHub project to explore its code.</p>
              <button
                className="new"
                onClick={() => dialog.current.showModal()}
              >
                Index repository
              </button>
            </div>
          ) : view === "evaluation" ? (
            <Evaluation key={repo + info.commit} repo={repo} revision={info.commit} />
          ) : view === "files" ? (
            <div className="page">
              <h1>Source explorer</h1>
              <label className="search">
                <Search />
                <input
                  value={filter}
                  placeholder="Filter indexed files"
                  onChange={(e) => L(e.target.value)}
                />
              </label>
              <div className="browse">
                <div>
                  {files.length > 0 && !visible.length && <button onClick={() => L("")}>No files found. Clear filter</button>}
                  {visible.slice(0, 300).map((p) => (
                    <button
                      key={p}
                      className={file?.path === p ? "picked" : ""}
                      onClick={() => showFile(p)}
                    >
                      {p}
                    </button>
                  ))}
                  {visible.length > 300 && (
                    <small>Filter to see more files.</small>
                  )}
                </div>
                <div>
                  {file ? (
                    <>
                      <strong>{file.path}</strong>
                      <Markdown {...md}>
                        {fence(file.content) +
                          ({
                            py: "python",
                            js: "javascript",
                            ts: "typescript",
                            md: "markdown",
                          }[file.path.split(".").pop()] || "plaintext") +
                          "\n" +
                          file.content
                            .slice(0, 40000)
                             +
                          "\n" +
                          fence(file.content)}
                      </Markdown>
                      {file.content.length > 40000 && (
                        <small>Preview limited to 40,000 characters.</small>
                      )}
                    </>
                  ) : (
                    <p>Select a file to preview its indexed version.</p>
                  )}
                </div>
              </div>
            </div>
          ) : view === "history" ? (
            <div className="page">
              <h1>Recent chats</h1>
              <p>Recent conversations for {repo}. Open a chat to continue it.</p>
              {!history.length && <button className="history" onClick={reset}>Ask your first question <ArrowUpRight /></button>}
              {history.map((h) => (
                <div key={h.id} className="chatRow">
                <button disabled={busy}
                  className="history"
                  onClick={() => showHistory(h)}
                >
                  <span>
                    {h.question}
                    <small>
                      {h.total} {h.total === 1 ? "question" : "questions"} · {h.revision.slice(0,8)}
                    </small>
                  </span>
                  <ChevronRight />
                </button>
                <div className="actions">
                  <button disabled={busy} onClick={() => editChat(h,false)}>Rename</button>
                  <button disabled={busy} onClick={() => editChat(h,true)}>Delete</button>
                </div>
                </div>
              ))}
            </div>
          ) : !turn ? (
            <div className="welcome dashboard">
              <div className="eyebrow"><GitBranch />{repo.split("/")[0]}</div>
              <h1>{repo.split("/")[1]}</h1>
              <div className="stats">
                <FileCode2 /> {fmt(info.files)} {info.files === 1 ? "file" : "files"}
                <Database /> {fmt(info.chunks)} chunks
              </div>
              <div className="languages">
                {Object.entries(info.extensions || {}).sort((a,b) => b[1]-a[1]).slice(0,5)
                  .map(([ext,n]) => <span key={ext}>{ext.slice(1).toUpperCase()} · {n}</span>)}
                <button className="stackShortcut" onClick={() => ask("/stack", false)}>
                  <Layers3 />Technology stack<ArrowUpRight />
                </button>
                {server.workflows && <button className="stackShortcut" onClick={() => ask("/docs", false)}><BookOpen />Guide</button>}
                {server.workflows && <button className="stackShortcut" onClick={() => ask("/review", false)}><Code2 />Review</button>}
              </div>
              <div className="suggest">
                {quickActions(repo, info).map(([title, question, action]) => {
                  const Icon = { overview: BookOpen, files: FileCode2, history: History, html: Code2, ask: Terminal }[action];
                  return (
                    <button key={action} onClick={() => quickAction(action, question)}>
                      <Icon /><strong>{title}</strong><small>{question}</small><ArrowUpRight />
                    </button>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="page response">
              {more && earlier.length > 0 && <button disabled={busy} onClick={() => showHistory(tip,earlier[0].id)}>Load earlier messages</button>}
              {earlier.map((row) => <article className="past" key={row.id}>
                <h2>{row.question}</h2>
                <small>{modeText[row.mode] || "Saved answer"} · {row.status}</small>
                <pre className="plain">{row.answer}</pre>
                {row.sources.map((s) => <a href={s.url} key={s.id} target="_blank" rel="noreferrer">[{s.id}] {s.file} L{s.start}–{s.end} </a>)}
              </article>)}
              <h2 ref={current}>{turn.question}</h2>
              <div className="stats">
                <img src="/mark.svg" /> RepoMind ·{" "}
                {!isOverview && !isStack && (turn.route || turn.revision?.slice(0, 8))}{" "}
                {turn.reranked && <span>Cross-encoder · </span>}
                {turn.graphBackend && <span>({turn.graphBackend}) </span>}
                <span role="status">
                  {turn.grounding?.needs_review ? "Check the cited evidence" : isStack ? "Technology stack" : isOverview ? "Repository overview" : statusText[turn.status] || turn.status}
                </span>
              </div>
              {turn.revision && turn.revision !== info.commit && <small>Saved answer from an older snapshot · {turn.revision.slice(0, 8)}</small>}
              {turn.contextUsed && <small>Used chat context.</small>}
              {turn.expanded && <small> · Expanded search</small>}
              {turn.mode ? <small> · {modeText[turn.mode]}</small> : turn.generating != null && <small> · {turn.generating ? "Gemini requested" : "Answered locally"}</small>}
              {["/docs", "/review"].includes(turn.question) && turn.status === "local" && (
                <button onClick={() => {
                  const url = URL.createObjectURL(new Blob([turn.answer], {type:"text/plain"}));
                  const a = document.createElement("a");
                  a.href = url; a.download = repo.split("/")[1] + "-" + turn.question.slice(1) + ".txt";
                  a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
                }}>Save report</button>
              )}
              {turn.warning && <div role="alert">{turn.warning}</div>}
              {isStack ? (
                <div className="overview stackResult">
                  {turn.answer.split("\n\n").map((row,i) => {
                    const [label, ...values] = row.split(" — ");
                    return values.length
                      ? <div className="stackRow" key={i}><strong>{label}</strong><span>{values.join(" — ")}</span></div>
                      : <p key={i}>{row}</p>;
                  })}
                </div>
              ) : isFile ? (
                <div className="fileResult">
                  {turn.status === "file" && turn.sources[0] ? (
                    <>
                      <h3><FileCode2 />{turn.sources[0].file}</h3>
                      {turn.answer ? <CopyBlock>{turn.answer}</CopyBlock> : <p>This file is empty.</p>}
                    </>
                  ) : (
                    <>
                      <p>{turn.answer}</p>
                      {turn.status === "file_choices" && turn.sources.map(s => (
                        <button key={s.id} className="history" disabled={busy}
                          onClick={() => ask("/file ./" + s.file, false)}>
                          <FileCode2 />{s.file}<ChevronRight />
                        </button>
                      ))}
                      {turn.status === "file_missing" && <button onClick={() => browseFiles()}>
                        <FileCode2 />Browse indexed files
                      </button>}
                    </>
                  )}
                </div>
              ) : ["no_results", "insufficient_evidence"].includes(turn.status) ? (
                <div className="recovery">
                  <strong>{turn.route === "review" ? "No matching review findings" : "No supporting passages in " + repo.split("/")[1]}</strong>
                  <p>{turn.route === "review" ? "These checks cover a limited set of patterns. Other issues may still exist." : "Try a filename, function name, or a phrase from the code."}</p>
                  <div className="actions">

                    <button onClick={() => ask("/overview", false)} disabled={busy}><BookOpen />View overview</button>
                    <button onClick={() => browseFiles()} disabled={busy}><FileCode2 />Browse files</button>
                    <button onClick={() => { I(turn.question); textarea.current.focus(); }}>Edit question</button>
                  </div>
                </div>
              ) : isOverview && introduction ? (
                <div className="overview">
                  <p>{introduction}</p>
                  {turn.answer.length > introduction.length && <details>
                    <summary>File map and references</summary>
                    <pre className="plain">{turn.answer.slice(introduction.length).trim()}</pre>
                  </details>}
                </div>
              ) : ["ast", "local", "retrieval_only"].includes(turn.status) ? (
                <pre className="plain">{turn.answer}</pre>
              ) : (
                <Markdown {...md}>{turn.answer}</Markdown>
              )}
              {turn.id && turn.revision === info.commit && !turn.question.startsWith("/") && !["review","file","ast","sources"].includes(turn.route) && (
                <div className="actions">
                  <button disabled={busy} onClick={() => ask(turn.question,false,true)}>Retry locally</button>
                  <button disabled={busy} onClick={() => ask(turn.question,true,true)}>Retry with Gemini</button>
                  <small>Replaces this answer. Gemini can receive your question, context and code. Charges may apply.</small>
                </div>
              )}
              {server.repairs && turn.route==="review" && turn.revision===info.commit && !busy &&
                <RepairPanel key={turn.id} repo={repo} revision={info.commit} />}
              <EvidenceCheck report={turn.grounding} />
              {turn.elapsed != null && (
                <div className="stats">
                  <Clock3 />
                  {turn.retrieval != null && <span>Retrieval {turn.retrieval} ms · </span>}
                  First text{" "}
                  {turn.first == null
                    ? "—"
                    : (turn.first / 1000).toFixed(2) + "s"}{" "}
                  · Total {(turn.elapsed / 1000).toFixed(2)}s
                </div>
              )}
              {turn.sources.length > 0 && turn.status !== "file_choices" && (
                <>
                  <h3>{isStack ? "Evidence" : isFile ? "Source" : isOverview ? "Indexed files" : "Retrieved passages"} ({turn.sources.length})</h3>
                  {turn.sources.map((s) => (
                    <a
                      className="source"
                      key={s.id}
                      href={s.url}
                      target="_blank"
                      rel="noreferrer"
                    >
                      [{s.id}] {s.file}{s.start != null && (" · L" + s.start + "–" + s.end)} <ArrowUpRight />
                    </a>
                  ))}
                </>
              )}
            </div>
          )}
        </section>
        {view === "ask" && info && (
          <footer>
            <div className="composer">
              <textarea
                ref={textarea}
                disabled={busy}
                rows="2"
                value={input}
                maxLength="4000"
                placeholder={"Ask about " + repo.split("/")[1] + " or type /overview"}
                aria-label="Question"
                onKeyDown={(e) => {
                  if (
                    e.key === "Enter" &&
                    !e.shiftKey &&
                    !e.nativeEvent.isComposing
                  ) {
                    e.preventDefault();
                    ask();
                  }
                }}
                onChange={(e) => I(e.target.value)}
              />
              <div className="tools">
                <button
                  disabled={busy}
                  aria-pressed={cloud}
                  onClick={() => C(!cloud)}
                >
                  {cloud ? <Cloud /> : <Terminal />}
                  {cloud ? "Gemini enabled" : "Local search"}
                </button>
                <span className="hint">Shift + Enter for a new line</span>
                {busy ? (
                  <button
                    aria-label="Stop"
                    className="send"
                    onClick={() => control.current.abort()}
                  >
                    <Square />
                  </button>
                ) : (
                  <button
                    className="send"
                    disabled={!input.trim()}
                    aria-label="Send"
                    onClick={() => ask()}
                  >
                    <ArrowUp />
                  </button>
                )}
              </div>
            </div>
            <small>
              {cloud
                ? "Gemini may receive your question, recent topics and source excerpts. Exact lookups stay local. API charges may apply."
                : "Local search uses the RepoMind server. Click Local search to enable Gemini."}
            </small>
          </footer>
        )}
      </main>
      <dialog
        ref={dialog}
        onCancel={(e) => {
          if (adding) e.preventDefault();
        }}
      >
        <form onSubmit={add}>
          <h2>Index a public repository</h2>
          <p>
            Use a GitHub URL or owner/repository. Existing indexes reuse
            unchanged embeddings.
          </p>
          <input
            required
            disabled={adding}
            placeholder="pallets/click"
            value={index}
            onChange={(e) => J(e.target.value)}
          />
          {server.branches && <label>Branch (optional)
            <input disabled={adding} placeholder="Default branch" value={branch} onChange={e => setBranch(e.target.value)} />
            <small>This replaces the selected repository’s active snapshot after a successful index.</small>
          </label>}
          <p role="status">{stage}</p>
          <div className="tools">
            <button
              type="button"
              disabled={adding}
              onClick={() => {
                G("");
                dialog.current.close();
              }}
            >
              Cancel
            </button>
            <button className="new" disabled={adding}>
              {adding ? "Indexing…" : "Index or refresh"}
            </button>
          </div>
        </form>
      </dialog>
    </div>
  );
}
createRoot(document.querySelector("#root")).render(<App />);
