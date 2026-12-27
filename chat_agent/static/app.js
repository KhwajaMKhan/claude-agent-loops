(function () {
  "use strict";

  const form = document.getElementById("composer");
  const input = document.getElementById("message-input");
  const sendButton = document.getElementById("send-button");
  const stopButton = document.getElementById("stop-button");
  const clearButton = document.getElementById("clear-button");
  const copyEventsButton = document.getElementById("copy-events-button");
  const list = document.getElementById("event-list");
  const status = document.getElementById("status");
  const statusText = document.getElementById("status-text");
  const notice = document.getElementById("notice");
  const modeSelect = document.getElementById("mode-select");
  const modeNote = document.getElementById("mode-note");
  const configList = document.getElementById("config-list");

  let controller = null;
  let currentRunId = null;
  let active = false;
  let history = [];
  const blocks = new Map();
  let config = { live_mode_available: false, runtimes: {} };
  let copyInFlight = false;

  /* One word only. The event stream carries the details. */
  const STATUS_LABELS = {
    idle: "Idle",
    waiting: "Waiting",
    running: "Running",
    stopping: "Stopping",
    completed: "Done",
    blocked: "Blocked",
    stopped: "Stopped",
    error: "Error",
  };

  function setStatus(state) {
    const known = STATUS_LABELS[state] ? state : "idle";
    status.dataset.state = known;
    statusText.textContent = STATUS_LABELS[known];
  }

  /* Short feedback for actions that add nothing to the event stream. */
  let noticeTimer = null;
  function showNotice(text) {
    clearTimeout(noticeTimer);
    notice.textContent = text;
    if (text) {
      noticeTimer = setTimeout(function () {
        notice.textContent = "";
      }, 8000);
    }
  }

  function topLevelEvents() {
    return Array.prototype.filter.call(list.children, function (item) {
      return item.tagName === "LI";
    });
  }

  function eventStreamText() {
    const heading = document.getElementById("events-heading");
    const title = heading ? heading.textContent.trim() : "Event stream";
    const events = topLevelEvents()
      .map(function (item) {
        return (item.innerText || "").trim();
      })
      .filter(Boolean)
      .join("\n\n");
    return events ? title + "\n\n" + events : "";
  }

  function selectEventStream() {
    const selection = window.getSelection();
    if (!selection) return;
    const range = document.createRange();
    range.selectNodeContents(list);
    selection.removeAllRanges();
    selection.addRange(range);
  }

  async function copyEventStream() {
    if (copyInFlight) return;
    const text = eventStreamText();
    if (!text || document.getElementById("empty-state")) {
      showNotice("Nothing to copy yet.");
      return;
    }
    copyInFlight = true;
    copyEventsButton.disabled = true;
    selectEventStream();
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        showNotice("Copied.");
        return;
      }
    } catch (e) {
      /* Fall through to the selected text so the person can copy it. */
    } finally {
      copyInFlight = false;
      copyEventsButton.disabled = false;
    }
    showNotice("Selected. Press Cmd+C or Ctrl+C.");
  }

  function setActive(isActive) {
    active = isActive;
    sendButton.disabled = isActive;
    stopButton.disabled = !isActive;
    input.setAttribute("aria-busy", isActive ? "true" : "false");
  }

  let stickToBottom = true;

  function nearBottom() {
    return list.scrollHeight - list.scrollTop - list.clientHeight < 48;
  }

  function scrollToEnd() {
    if (!stickToBottom) return;
    list.scrollTop = list.scrollHeight;
  }

  list.addEventListener("scroll", function () {
    stickToBottom = nearBottom();
  });

  function resetEventStream() {
    stickToBottom = true;
    list.innerHTML = "";
    const li = document.createElement("li");
    li.className = "empty";
    li.id = "empty-state";
    li.textContent = "No events yet. Send a message to start a stream.";
    list.appendChild(li);
    blocks.clear();
  }

  function addBlock(kind, label, extraClass) {
    const empty = document.getElementById("empty-state");
    if (empty) empty.remove();
    const li = document.createElement("li");
    li.className = "block " + kind + (extraClass ? " " + extraClass : "");
    const head = document.createElement("div");
    head.className = "block-head";
    const kindEl = document.createElement("span");
    kindEl.className = "block-kind";
    kindEl.textContent = label;
    const stateEl = document.createElement("span");
    stateEl.className = "block-state";
    head.append(kindEl, stateEl);
    const body = document.createElement("div");
    body.className = "block-body";
    li.append(head, body);
    list.appendChild(li);
    scrollToEnd();
    return { li, head, kindEl, stateEl, body };
  }

  function addMeta(text) {
    const b = addBlock("meta", "Stream");
    b.body.textContent = text;
    return b;
  }

  function linkFor(url, text) {
    const a = document.createElement("a");
    try {
      const parsed = new URL(url);
      if (parsed.protocol === "https:" || parsed.protocol === "http:")
        a.href = parsed.href;
    } catch (e) {
      /* leave as plain text */
    }
    a.textContent = text || url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    return a;
  }

  function prettyJson(value) {
    if (typeof value !== "string") return JSON.stringify(value, null, 2);
    try {
      return JSON.stringify(JSON.parse(value), null, 2);
    } catch (e) {
      return value;
    }
  }

  function isBlockStart(line) {
    return (
      /^\s*```/.test(line) ||
      /^(#{1,3})\s+\S/.test(line) ||
      /^\s*[-*+]\s+\S/.test(line) ||
      /^\s*\d+\.\s+\S/.test(line)
    );
  }

  function isLeftFlanking(src, index, markerLength) {
    const before = index > 0 ? src.charAt(index - 1) : "";
    const after = src.charAt(index + markerLength);
    if (!after || /\s/.test(after)) return false;
    return !before || /[\s([{"']/.test(before) || /[^\w*]/.test(before);
  }

  function isRightFlanking(src, index) {
    const before = index > 0 ? src.charAt(index - 1) : "";
    const after = src.charAt(index + 1);
    if (!before || /\s/.test(before)) return false;
    return !after || /[\s)\]}.,;:!?"']/.test(after) || /[^\w*]/.test(after);
  }

  function appendInline(parent, text) {
    const src = String(text || "");
    let i = 0;
    while (i < src.length) {
      if (src.charAt(i) === "`") {
        const end = src.indexOf("`", i + 1);
        if (end !== -1) {
          const code = document.createElement("code");
          code.textContent = src.slice(i + 1, end);
          parent.appendChild(code);
          i = end + 1;
          continue;
        }
      }
      if (src.slice(i, i + 2) === "**") {
        const end = src.indexOf("**", i + 2);
        if (end !== -1) {
          const strong = document.createElement("strong");
          appendInline(strong, src.slice(i + 2, end));
          parent.appendChild(strong);
          i = end + 2;
          continue;
        }
      }
      if (src.charAt(i) === "[") {
        const close = src.indexOf("]", i + 1);
        if (close !== -1 && src.charAt(close + 1) === "(") {
          const urlEnd = src.indexOf(")", close + 2);
          if (urlEnd !== -1) {
            const label = src.slice(i + 1, close);
            const url = src.slice(close + 2, urlEnd).trim();
            const link = linkFor(url, label);
            if (link.getAttribute("href")) parent.appendChild(link);
            else parent.appendChild(document.createTextNode(label || url));
            i = urlEnd + 1;
            continue;
          }
        }
      }
      if (
        src.charAt(i) === "*" &&
        src.charAt(i + 1) !== "*" &&
        isLeftFlanking(src, i, 1)
      ) {
        let end = i + 1;
        while (end < src.length) {
          if (src.charAt(end) === "*" && src.charAt(end + 1) !== "*" && isRightFlanking(src, end)) break;
          end += 1;
        }
        if (end < src.length) {
          const em = document.createElement("em");
          appendInline(em, src.slice(i + 1, end));
          parent.appendChild(em);
          i = end + 1;
          continue;
        }
      }
      let next = i + 1;
      while (next < src.length && "`*[ ".indexOf(src.charAt(next)) === -1) next += 1;
      parent.appendChild(document.createTextNode(src.slice(i, next)));
      i = next;
    }
  }

  function renderMarkdown(container, source) {
    container.replaceChildren();
    container.classList.add("markdown");
    const lines = String(source || "").replace(/\r\n/g, "\n").split("\n");
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        i += 1;
        continue;
      }
      if (line.trim().indexOf("```") === 0) {
        const fence = [];
        i += 1;
        while (i < lines.length && lines[i].trim().indexOf("```") !== 0) {
          fence.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1;
        const pre = document.createElement("pre");
        const code = document.createElement("code");
        code.textContent = fence.join("\n");
        pre.appendChild(code);
        container.appendChild(pre);
        continue;
      }
      const heading = /^(#{1,3})\s+(.*)$/.exec(line);
      if (heading) {
        const el = document.createElement(heading[1].length === 1 ? "h3" : "h4");
        appendInline(el, heading[2]);
        container.appendChild(el);
        i += 1;
        continue;
      }
      if (/^\s*[-*+]\s+\S/.test(line)) {
        const ul = document.createElement("ul");
        while (i < lines.length && /^\s*[-*+]\s+\S/.test(lines[i])) {
          const li = document.createElement("li");
          appendInline(li, lines[i].replace(/^\s*[-*+]\s+/, ""));
          ul.appendChild(li);
          i += 1;
        }
        container.appendChild(ul);
        continue;
      }
      if (/^\s*\d+\.\s+\S/.test(line)) {
        const ol = document.createElement("ol");
        while (i < lines.length && /^\s*\d+\.\s+\S/.test(lines[i])) {
          const li = document.createElement("li");
          appendInline(li, lines[i].replace(/^\s*\d+\.\s+/, ""));
          i += 1;
          while (
            i < lines.length &&
            lines[i].trim() &&
            !isBlockStart(lines[i])
          ) {
            li.appendChild(document.createTextNode(" "));
            appendInline(li, lines[i].trim());
            i += 1;
          }
          ol.appendChild(li);
        }
        container.appendChild(ol);
        continue;
      }
      const p = document.createElement("p");
      appendInline(p, line.trim());
      i += 1;
      while (i < lines.length && lines[i].trim() && !isBlockStart(lines[i])) {
        p.appendChild(document.createElement("br"));
        appendInline(p, lines[i].trim());
        i += 1;
      }
      container.appendChild(p);
    }
  }

  function prettyPrintAssistant(entry) {
    if (!entry || !entry.body) return;
    const source = entry.rawText != null ? entry.rawText : entry.body.textContent;
    entry.rawText = source;
    renderMarkdown(entry.body, source);
  }

  function handleEvent(ev) {
    switch (ev.type) {
      case "stream_open":
        currentRunId = ev.run_id;
        setStatus("waiting");
        return;

      case "status":
        /* The server sends "idle" right after "done". Keep the outcome that "done" set. */
        if (ev.state !== "idle") setStatus(ev.state || "running");
        return;

      case "run_start":
        return;

      case "guardrail": {
        const decision = ev.decision || "info";
        const names = {
          allow: "Guardrail: allowed",
          disallow: "Guardrail: blocked",
          flag: "Guardrail: untrusted content flagged",
          deny: "Guardrail: tool denied",
          redact: "Guardrail: redacted",
          filter: "Guardrail: domain filter",
        };
        const b = addBlock(
          "guardrail",
          names[decision] || "Guardrail",
          decision,
        );
        b.stateEl.textContent =
          "Stage: " + (ev.stage || "") + " · Category: " + (ev.category || "");
        b.body.textContent = ev.message || "";
        if (Array.isArray(ev.removed_urls) && ev.removed_urls.length) {
          b.body.textContent += "\nRemoved: " + ev.removed_urls.join(", ");
        }
        return;
      }

      case "message_start": {
        const m = ev.message || {};
        const b = addMeta(
          "Assistant message started" + (m.model ? " · model: " + m.model : ""),
        );
        b.li.dataset.messageId = m.id || "";
        return;
      }

      case "content_block_start": {
        const block = ev.content_block || {};
        const key =
          (ev.index !== undefined ? ev.index : "?") + ":" + blocks.size;
        let entry;
        if (block.type === "text") {
          entry = addBlock("assistant", "Assistant text", "pending");
          entry.stateEl.textContent = "Streaming";
          entry.rawText = "";
        } else if (block.type === "thinking") {
          entry = addBlock("thinking", "Thinking summary", "pending");
          entry.stateEl.textContent = "Streaming";
          entry.body.textContent = block.thinking || "";
        } else if (
          block.type === "tool_use" ||
          block.type === "server_tool_use"
        ) {
          const kindLabel =
            block.type === "server_tool_use" ? "Server tool call" : "Tool call";
          entry = addBlock(
            "tool",
            kindLabel + ": " + (block.name || "unknown"),
            "pending",
          );
          entry.stateEl.textContent = "Receiving input";
          entry.input = "";
          entry.startInput = block.input || {};
          const pre = document.createElement("pre");
          pre.setAttribute(
            "aria-label",
            "Input for tool " + (block.name || "unknown"),
          );
          entry.body.appendChild(pre);
          entry.pre = pre;
        } else if (block.type === "web_search_tool_result") {
          // The following web_search_tool_result event renders the checked results.
          blocks.set(ev.index, { type: block.type, li: null });
          return;
        } else {
          entry = addBlock(
            "meta",
            "Content block: " + (block.type || "unknown"),
          );
          entry.body.textContent = prettyJson(block);
        }
        entry.type = block.type;
        blocks.set(ev.index, entry);
        return;
      }

      case "content_block_delta": {
        const entry = blocks.get(ev.index);
        const delta = ev.delta || {};
        if (!entry || !entry.li) return;
        if (delta.type === "text_delta") {
          entry.rawText = (entry.rawText || "") + (delta.text || "");
          entry.body.textContent = entry.rawText;
        } else if (delta.type === "thinking_delta")
          entry.body.textContent += delta.thinking || "";
        else if (delta.type === "input_json_delta" && entry.pre) {
          entry.input += delta.partial_json || "";
          entry.pre.textContent = entry.input;
        }
        scrollToEnd();
        return;
      }

      case "content_block_stop": {
        const entry = blocks.get(ev.index);
        if (!entry || !entry.li) return;
        entry.li.classList.remove("pending");
        if (entry.type === "tool_use" || entry.type === "server_tool_use") {
          entry.stateEl.textContent = "Input complete";
          if (entry.pre)
            entry.pre.textContent = prettyJson(entry.input || entry.startInput);
        } else if (entry.type === "text" || entry.type === "thinking") {
          entry.stateEl.textContent = "Complete";
          if (entry.type === "text") {
            entry.finalText = entry.rawText || entry.body.textContent;
            prettyPrintAssistant(entry);
          }
        }
        return;
      }

      case "tool_call":
        return;

      case "tool_result": {
        const b = addBlock(
          "result",
          "Tool result: " +
            (ev.name || "unknown") +
            (ev.denied ? " (denied)" : ev.is_error ? " (error)" : ""),
        );
        b.stateEl.textContent = ev.denied
          ? "Not executed"
          : ev.is_error
            ? "Returned an error"
            : "Returned successfully";
        const pre = document.createElement("pre");
        pre.textContent = prettyJson(ev.content || "");
        b.body.appendChild(pre);
        return;
      }

      case "web_search_tool_result": {
        const b = addBlock("search", "Web search results");
        const results = ev.results || [];
        if (ev.error) {
          b.stateEl.textContent = "Search failed";
          b.body.textContent =
            "The web search did not return results" +
            (ev.error.error_code ? " (" + ev.error.error_code + ")." : ".");
          return;
        }
        b.stateEl.textContent =
          results.length + " result" + (results.length === 1 ? "" : "s");
        const ul = document.createElement("ul");
        ul.className = "search-results";
        results.forEach(function (r) {
          const li = document.createElement("li");
          li.appendChild(linkFor(r.url, r.title || r.url));
          if (r.demonstration_fixture) {
            const fixtureTag = document.createElement("span");
            fixtureTag.className = "untrusted-tag";
            fixtureTag.textContent = "Local demonstration fixture";
            li.appendChild(fixtureTag);
          }
          if (r.untrusted) {
            const tag = document.createElement("span");
            tag.className = "untrusted-tag";
            tag.textContent = "Untrusted content";
            li.appendChild(tag);
          }
          const urlLine = document.createElement("span");
          urlLine.className = "snippet";
          urlLine.textContent = r.url || "";
          li.appendChild(urlLine);
          if (r.snippet) {
            const snip = document.createElement("span");
            snip.className = "snippet";
            snip.textContent = r.snippet;
            li.appendChild(snip);
          }
          ul.appendChild(li);
        });
        b.body.appendChild(ul);
        return;
      }

      case "tool_results_submitted":
        addMeta(ev.message || "Tool results returned to the model.");
        return;

      case "message_delta":
        return;

      case "message_stop":
        addMeta("Assistant message stopped.");
        return;

      case "text": {
        const b = addBlock("guardrail", "Guardrail response", "disallow");
        b.body.textContent = ev.text || "";
        return;
      }

      case "error": {
        const err = ev.error || {};
        const b = addBlock("error", "Error: " + (err.type || "unknown"));
        b.stateEl.textContent = "The response did not finish";
        b.body.textContent =
          (err.message || "Something went wrong.") +
          " You can change the message and send it again, or switch to mock mode.";
        return;
      }

      case "done": {
        const states = {
          completed: "Completed",
          blocked: "Blocked by guardrail",
          stopped: "Stopped by user",
          error: "Ended with an error",
        };
        const b = addBlock(
          "done",
          "Completion: " + (states[ev.state] || ev.state || "finished"),
        );
        b.body.textContent =
          "Final state: " +
          (states[ev.state] || ev.state) +
          (ev.reason ? " · Reason: " + ev.reason : "") +
          " · Model called: " +
          (ev.model_called ? "yes" : "no");
        b.li.dataset.state = ev.state || "";
        setStatus(ev.state);
        return;
      }

      default:
        return;
    }
  }

  function parseFrames(buffer, onEvent) {
    let rest = buffer.replace(/\r\n/g, "\n");
    let idx;
    while ((idx = rest.indexOf("\n\n")) !== -1) {
      const frame = rest.slice(0, idx);
      rest = rest.slice(idx + 2);
      const data = frame
        .split("\n")
        .filter(function (line) {
          return line.indexOf("data:") === 0;
        })
        .map(function (line) {
          return line.slice(5).replace(/^ /, "");
        })
        .join("\n");
      if (!data) continue;
      try {
        onEvent(JSON.parse(data));
      } catch (e) {
        /* ignore malformed frame */
      }
    }
    return rest;
  }

  async function send(message) {
    blocks.clear();
    stickToBottom = true;
    const user = addBlock("user", "You");
    user.body.textContent = message;

    controller = new AbortController();
    currentRunId =
      window.crypto && crypto.randomUUID
        ? crypto.randomUUID()
        : String(Date.now());
    setActive(true);
    setStatus("waiting");
    showNotice("");
    let finalText = "";
    let toolsUsed = [];
    let finished = false;

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({
          message: message,
          mode: modeSelect.value,
          run_id: currentRunId,
          history: history,
        }),
        signal: controller.signal,
      });
      if (!response.ok || !response.body) {
        let detail = "The server responded with HTTP " + response.status + ".";
        try {
          const j = await response.json();
          if (j.error) detail = j.error;
        } catch (e) {
          /* keep default */
        }
        handleEvent({
          type: "error",
          error: { type: "http_error", message: detail },
        });
        setStatus("error");
        return;
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      const assistantParts = [];
      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        buffer = parseFrames(buffer, function (ev) {
          handleEvent(ev);
          if (
            ev.type === "content_block_delta" &&
            ev.delta &&
            ev.delta.type === "text_delta"
          )
            assistantParts.push(ev.delta.text || "");
          if (ev.type === "done") {
            finished = true;
            toolsUsed = ev.tools || [];
          }
        });
      }
      finalText = assistantParts.join("");
      if (!finished) {
        handleEvent({
          type: "error",
          error: {
            type: "connection_closed",
            message: "The stream closed before a completion event arrived.",
          },
        });
        setStatus("error");
      }
      if (finalText) {
        history.push(
          { role: "user", content: message },
          { role: "assistant", content: finalText, tools: toolsUsed },
        );
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        const b = addBlock("done", "Completion: Stopped by user");
        b.body.textContent =
          "Final state: Stopped by user. The stream was closed.";
        setStatus("stopped");
      } else {
        handleEvent({
          type: "error",
          error: {
            type: "network_error",
            message:
              "Could not connect to the local server. Check that it is still running.",
          },
        });
        setStatus("error");
      }
    } finally {
      setActive(false);
      controller = null;
      currentRunId = null;
      if (
        status.dataset.state === "running" ||
        status.dataset.state === "waiting"
      )
        setStatus("idle");
      scrollToEnd();
      input.focus({ preventScroll: true });
    }
  }

  async function stop() {
    if (!active) return;
    stopButton.disabled = true;
    setStatus("stopping");
    if (currentRunId) {
      try {
        await fetch("/api/chat/stop", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ run_id: currentRunId }),
        });
      } catch (e) {
        /* abort below still closes the stream */
      }
    }
    if (controller) controller.abort();
  }

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    if (active) return;
    const message = input.value.trim();
    if (!message) {
      showNotice("Type a message before sending.");
      input.focus();
      return;
    }
    input.value = "";
    send(message);
  });

  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      form.requestSubmit();
    }
  });

  stopButton.addEventListener("click", stop);

  copyEventsButton.addEventListener("click", function () {
    copyEventStream();
  });

  clearButton.addEventListener("click", function () {
    if (active) stop();
    resetEventStream();
    history = [];
    setStatus("idle");
    showNotice("");
    input.focus();
  });

  document.querySelectorAll(".example").forEach(function (btn) {
    btn.addEventListener("click", function () {
      input.value = btn.dataset.prompt || "";
      input.focus();
    });
  });

  function runtimeInfo(mode) {
    const runtimes = config.runtimes || {};
    return runtimes[mode] || {};
  }

  function updateModeNote() {
    if (config.policy_loaded === false) {
      modeNote.textContent =
        "The guardrail policy could not be loaded. Requests are blocked, and the model is not called. Restore guardrails/policy.json and restart the server.";
      return;
    }
    const mode = modeSelect.value;
    const info = runtimeInfo(mode);
    if (mode !== "mock" && info.available === false) {
      modeNote.textContent =
        (info.label || mode) +
        " is unavailable. " +
        (info.reason || "A required setting is missing.") +
        " Switch to mock mode, or fix that requirement and restart the server.";
      return;
    }
    if (mode === "manual") {
      modeNote.textContent =
        "Manual loop: this lab owns the Messages API tool loop, including the custom project, calculator, and local-docs tools.";
    } else if (mode === "agent_sdk") {
      modeNote.textContent =
        "Hybrid loop: Claude Agent SDK owns the tool loop on this machine. It has WebSearch and WebFetch, limited to the domain allowlist, plus the custom project, calculator, and local-docs tools.";
    } else if (mode === "managed_agents") {
      modeNote.textContent =
        "Fully managed loop: Managed Agents hosts the session in Anthropic's cloud with limited networking and the domain allowlist. The same custom project, calculator, and local-docs tools run on this machine when the cloud agent asks for them.";
    } else {
      modeNote.textContent =
        "Mock mode uses a local simulator of the manual loop and needs no API key.";
    }
  }
  modeSelect.addEventListener("change", async function () {
    if (active) await stop();
    resetEventStream();
    history = [];
    updateModeNote();
    setStatus("idle");
    showNotice("Mode changed. Conversation cleared.");
    input.focus({ preventScroll: true });
  });

  fetch("/api/config")
    .then(function (r) {
      return r.json();
    })
    .then(function (cfg) {
      config = cfg;
      if (["mock", "manual", "live", "agent_sdk", "managed_agents"].indexOf(cfg.default_mode) !== -1)
        modeSelect.value = cfg.default_mode === "live" ? "manual" : cfg.default_mode;
      const runtimeRows = Object.keys(cfg.runtimes || {}).map(function (name) {
        const info = cfg.runtimes[name] || {};
        return [
          (info.label || name) + " available",
          info.available ? "Yes" : "No. " + (info.reason || "Unavailable"),
        ];
      });
      const rows = [
        ["Default mode", cfg.default_mode],
        ["Live model", cfg.model],
        ["Web search tool type", cfg.web_search_tool_type],
        ["Allowed tools", (cfg.allowed_tools || []).join(", ")],
        ["Allowed search domains", (cfg.allowed_domains || []).join(", ")],
        ["Guardrail policy", cfg.policy_loaded === false ? "Not loaded. Model calls are blocked." : "Loaded"],
      ].concat(runtimeRows);
      configList.innerHTML = "";
      rows.forEach(function (row) {
        const dt = document.createElement("dt");
        dt.textContent = row[0];
        const dd = document.createElement("dd");
        dd.textContent = row[1] || "";
        configList.append(dt, dd);
      });
      updateModeNote();
    })
    .catch(function () {
      modeNote.textContent =
        "Could not load the server configuration. Reload the page to try again.";
    });
})();
