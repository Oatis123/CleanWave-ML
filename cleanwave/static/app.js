(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const els = {
    inputPath: $("input-path"),
    outputPath: $("output-path"),
    tmpPath: $("tmp-path"),
    youtubeUrl: $("youtube-url"),
    youtubeInfo: $("youtube-info"),
    btnYoutube: $("btn-youtube"),
    configYaml: $("config-yaml"),
    configStatus: $("config-status"),
    fileInput: $("file-input"),
    uploadZone: $("upload-zone"),
    uploadInfo: $("upload-info"),
    btnLoad: $("btn-load"),
    btnSave: $("btn-save"),
    btnRun: $("btn-run"),
    btnClearLog: $("btn-clear-log"),
    statusPill: $("status-pill"),
    progressFill: $("progress-fill"),
    progressLabel: $("progress-label"),
    progressPct: $("progress-pct"),
    progressTrack: document.querySelector(".progress-track"),
    log: $("log"),
    runHint: $("run-hint"),
    resultsCount: $("results-count"),
    wavSelect: $("wav-select"),
    player: $("player"),
    metaBody: $("meta-body"),
  };

  function looksLikeYoutube(s) {
    if (!s) return false;
    const t = s.trim().toLowerCase();
    return (
      t.includes("youtube.com/") ||
      t.includes("youtu.be/") ||
      t.includes("youtube-nocookie.com/") ||
      t.includes("music.youtube.com/")
    );
  }

  let pollTimer = null;
  let lastLogLen = 0;
  let running = false;
  let downloading = false;
  let logClearedAt = 0;
  /** @type {Map<string, {text: string, mtime: number, duration: string}>} */
  let sampleIndex = new Map();
  let currentOutput = "output_dataset";
  /** Input path that came from YouTube temp — clear after pipeline finishes */
  let pendingYtInput = null;

  function isYoutubeTempPath(p) {
    if (!p) return false;
    const s = String(p).replace(/\\/g, "/").toLowerCase();
    return s.includes("cleanwave_youtube");
  }

  function syncBusyButtons() {
    const busy = running || downloading;
    els.btnRun.disabled = busy;
    if (els.btnYoutube) els.btnYoutube.disabled = busy;
  }

  function setPill(state, label) {
    els.statusPill.dataset.state = state;
    els.statusPill.textContent = label || state;
  }

  function setProgress(pct, label) {
    const p = Math.max(0, Math.min(100, Math.round(pct * 100)));
    els.progressFill.style.width = `${p}%`;
    els.progressPct.textContent = `${p}%`;
    if (label) els.progressLabel.textContent = label;
    if (els.progressTrack) {
      els.progressTrack.setAttribute("aria-valuenow", String(p));
    }
  }

  function appendLog(full) {
    if (!full) return;
    const text = logClearedAt > 0 ? full.slice(logClearedAt) : full;
    if (text.length === lastLogLen && full.length >= lastLogLen) return;
    els.log.textContent = text || full;
    lastLogLen = text.length;
    els.log.scrollTop = els.log.scrollHeight;
  }

  function setRunning(isRunning) {
    running = isRunning;
    els.btnRun.classList.toggle("running", isRunning && !downloading);
    els.btnRun.querySelector(".btn-label").textContent = downloading
      ? "Wait — YouTube…"
      : isRunning
        ? "Running…"
        : "Run pipeline";
    syncBusyButtons();
  }

  function setDownloading(isDownloading) {
    downloading = isDownloading;
    if (isDownloading) {
      els.btnRun.querySelector(".btn-label").textContent = "Wait — YouTube…";
    } else if (!running) {
      els.btnRun.querySelector(".btn-label").textContent = "Run pipeline";
    }
    syncBusyButtons();
  }

  function clearYoutubeTempInput() {
    const cur = (els.inputPath.value || "").trim();
    if (pendingYtInput && cur === pendingYtInput) {
      els.inputPath.value = "";
    } else if (isYoutubeTempPath(cur)) {
      els.inputPath.value = "";
    }
    pendingYtInput = null;
    if (els.youtubeInfo) {
      els.youtubeInfo.textContent =
        "Long videos and Shorts · yt-dlp downloads best audio, then the pipeline slices it. Temp file is removed after processing.";
    }
  }

  async function api(path, options = {}) {
    const res = await fetch(path, options);
    let data = null;
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      data = await res.json();
    } else {
      data = { detail: await res.text() };
    }
    if (!res.ok) {
      const msg =
        (data && (data.detail || data.message)) || `HTTP ${res.status}`;
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
    return data;
  }

  async function loadConfig() {
    const data = await api("/api/config");
    els.configYaml.value = data.yaml_text || "";
    els.configStatus.textContent = "loaded";
  }

  async function saveConfig() {
    try {
      const data = await api("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ yaml_text: els.configYaml.value }),
      });
      els.configStatus.textContent = data.message || "saved";
    } catch (err) {
      els.configStatus.textContent = err.message;
    }
  }

  async function uploadFiles(fileList) {
    if (!fileList || !fileList.length) return;
    const fd = new FormData();
    for (const f of fileList) fd.append("files", f);
    els.uploadInfo.textContent = `uploading ${fileList.length} file(s)…`;
    try {
      const data = await api("/api/upload", { method: "POST", body: fd });
      els.inputPath.value = data.path;
      els.uploadInfo.textContent =
        data.count === 1
          ? `ready: ${fileList[0].name}`
          : `ready: ${data.count} files → ${data.path}`;
    } catch (err) {
      els.uploadInfo.textContent = err.message;
    }
  }

  async function fetchYoutube() {
    if (running || downloading) return;
    const url = (
      (els.youtubeUrl && els.youtubeUrl.value) ||
      (els.inputPath.value || "")
    ).trim();
    if (!url) {
      if (els.youtubeInfo) {
        els.youtubeInfo.textContent = "paste a YouTube or Shorts URL first";
      }
      return;
    }
    if (!looksLikeYoutube(url)) {
      if (els.youtubeInfo) {
        els.youtubeInfo.textContent =
          "not a YouTube URL — use watch, Shorts, or youtu.be";
      }
      return;
    }

    setDownloading(true);
    if (els.youtubeInfo) {
      els.youtubeInfo.textContent =
        "downloading audio… pipeline locked until this finishes";
    }
    setPill("running", "youtube");
    setProgress(0, "Fetching YouTube…");
    els.log.textContent = "[YouTube] Starting download…\n";
    lastLogLen = 0;
    logClearedAt = 0;

    // Poll log while the sync download request is in flight
    const poll = setInterval(async () => {
      try {
        const s = await api("/api/status");
        if (s.log) appendLog(s.log);
      } catch {
        /* ignore */
      }
    }, 400);

    try {
      const data = await api("/api/youtube", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
      });
      els.inputPath.value = data.path;
      pendingYtInput = data.path;
      if (els.youtubeUrl && !els.youtubeUrl.value.trim()) {
        els.youtubeUrl.value = url;
      }
      if (els.youtubeInfo) {
        els.youtubeInfo.textContent = `ready: ${data.filename} — press Run pipeline (temp removed after)`;
      }
      setPill("idle", "ready");
      setProgress(0, "YouTube audio ready");
      try {
        const s = await api("/api/status");
        if (s.log) appendLog(s.log);
      } catch {
        /* ignore */
      }
      els.log.textContent +=
        (els.log.textContent.endsWith("\n") ? "" : "\n") +
        `[YouTube] ${data.message || data.path}\n`;
    } catch (err) {
      if (els.youtubeInfo) els.youtubeInfo.textContent = err.message;
      setPill("error", "error");
      setProgress(0, "YouTube failed");
      els.log.textContent += `\n[YouTube] ERROR: ${err.message}\n`;
    } finally {
      clearInterval(poll);
      setDownloading(false);
    }
  }

  function renderResults(rows, output) {
    const n = rows.length;
    currentOutput = output || els.outputPath.value || "output_dataset";
    els.resultsCount.textContent = `${n} sample${n === 1 ? "" : "s"}`;

    sampleIndex = new Map();
    rows.forEach((r) => {
      if (!r.audio_file) return;
      sampleIndex.set(r.audio_file, {
        text: r.text || "",
        mtime: Number(r.mtime) || 0,
        duration: r.duration != null ? String(r.duration) : "",
      });
    });

    // dropdown
    els.wavSelect.innerHTML = "";
    if (!n) {
      els.wavSelect.disabled = true;
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "— no samples —";
      els.wavSelect.appendChild(opt);
      stopPlayer();
      setPreviewText(null, null);
    } else {
      els.wavSelect.disabled = false;
      rows.forEach((r, i) => {
        const opt = document.createElement("option");
        opt.value = r.audio_file || "";
        const label = r.audio_file || `sample ${i + 1}`;
        const snip = (r.text || "").slice(0, 48);
        opt.textContent = snip ? `${label} — ${snip}` : label;
        els.wavSelect.appendChild(opt);
      });
    }

    // table
    els.metaBody.innerHTML = "";
    if (!n) {
      const tr = document.createElement("tr");
      tr.className = "empty-row";
      tr.innerHTML =
        '<td colspan="3">Run the pipeline to populate metadata.csv</td>';
      els.metaBody.appendChild(tr);
      return;
    }

    rows.forEach((r) => {
      const tr = document.createElement("tr");
      tr.dataset.file = r.audio_file || "";
      const dur = r.duration != null && r.duration !== "" ? r.duration : "—";
      tr.innerHTML = `
        <td>${escapeHtml(r.audio_file || "")}</td>
        <td>${escapeHtml(r.text || "")}</td>
        <td>${escapeHtml(String(dur))}</td>`;
      tr.addEventListener("click", () => {
        els.wavSelect.value = r.audio_file || "";
        selectAudio(r.audio_file, currentOutput);
      });
      els.metaBody.appendChild(tr);
    });

    if (rows[0] && rows[0].audio_file) {
      els.wavSelect.value = rows[0].audio_file;
      selectAudio(rows[0].audio_file, currentOutput);
    }
  }

  function highlightRow(file) {
    els.metaBody.querySelectorAll("tr").forEach((tr) => {
      tr.classList.toggle("selected", tr.dataset.file === file);
    });
  }

  function stopPlayer() {
    try {
      els.player.pause();
    } catch {
      /* ignore */
    }
    els.player.removeAttribute("src");
    els.player.load();
  }

  function setPreviewText(file, text) {
    const el = $("preview-text");
    if (!el) return;
    if (!file) {
      el.textContent = "Select a sample to hear it with its transcript.";
      return;
    }
    el.innerHTML = `<strong>${escapeHtml(file)}</strong>${escapeHtml(
      text || "(no transcript)"
    )}`;
  }

  function selectAudio(relPath, output) {
    if (!relPath) return;
    const out = output || currentOutput || els.outputPath.value || "output_dataset";
    const meta = sampleIndex.get(relPath) || { text: "", mtime: 0 };
    // v=mtime forces a new URL after each pipeline rewrite of the same filename
    const url =
      `/api/audio?path=${encodeURIComponent(relPath)}` +
      `&output=${encodeURIComponent(out)}` +
      `&v=${meta.mtime || Date.now()}`;

    try {
      els.player.pause();
    } catch {
      /* ignore */
    }
    els.player.src = url;
    els.player.load();
    setPreviewText(relPath, meta.text);
    highlightRow(relPath);
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function loadResults(output) {
    const out = output || els.outputPath.value || "output_dataset";
    try {
      const data = await api(
        `/api/results?output=${encodeURIComponent(out)}`
      );
      renderResults(data.rows || [], out);
    } catch {
      /* ignore empty / missing */
    }
  }

  async function pollStatus() {
    try {
      const s = await api("/api/status");
      appendLog(s.log || "");

      // Server-side download lock (e.g. another tab / embedded in run)
      if (s.downloading && !downloading) {
        setDownloading(true);
      } else if (!s.downloading && downloading && !running) {
        // only auto-clear if we didn't start local fetchYoutube
      }

      if (s.downloading && s.running) {
        setRunning(true);
        setDownloading(true);
        setPill("running", "youtube");
        setProgress(s.progress || 0, "Downloading YouTube…");
        els.runHint.textContent = "youtube download";
      } else if (s.running) {
        setDownloading(false);
        setRunning(true);
        setPill("running", "running");
        const total = s.total || 0;
        const done = s.done || 0;
        setProgress(
          s.progress || 0,
          total ? `Processing… (${done}/${total})` : "Processing…"
        );
        els.runHint.textContent = total ? `${done}/${total} files` : "pipeline";
      } else if (s.status === "done") {
        setDownloading(false);
        setRunning(false);
        setPill("done", "done");
        setProgress(1, "Done");
        els.runHint.textContent = "complete";
        clearYoutubeTempInput();
        stopPolling();
        await loadResults(s.output);
      } else if (s.status === "error") {
        setDownloading(false);
        setRunning(false);
        setPill("error", "error");
        setProgress(s.progress || 0, "Finished with errors");
        els.runHint.textContent = "error";
        // Still remove YouTube temp after a failed run (server already cleans)
        clearYoutubeTempInput();
        stopPolling();
        await loadResults(s.output);
      } else if (s.status === "running" && !s.running) {
        // race: finished between ticks
        setDownloading(false);
        setRunning(false);
        clearYoutubeTempInput();
        stopPolling();
        await loadResults(s.output);
      }
    } catch (err) {
      console.error(err);
    }
  }

  function startPolling() {
    stopPolling();
    pollTimer = setInterval(pollStatus, 500);
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  async function runPipeline() {
    if (running || downloading) return;
    let input_path = (els.inputPath.value || "").trim();
    // Allow running straight from the YouTube field without a prior Fetch
    if (!input_path && els.youtubeUrl) {
      const yt = (els.youtubeUrl.value || "").trim();
      if (yt) {
        input_path = yt;
        els.inputPath.value = yt;
      }
    }
    if (!input_path) {
      els.configStatus.textContent = "set an input path or YouTube URL first";
      setPill("error", "no input");
      return;
    }

    if (isYoutubeTempPath(input_path)) {
      pendingYtInput = input_path;
    }

    logClearedAt = 0;
    lastLogLen = 0;
    els.log.textContent = "";
    setRunning(true);
    setPill("running", "starting");
    setProgress(
      0,
      looksLikeYoutube(input_path) ? "YouTube → pipeline…" : "Starting…"
    );

    try {
      const data = await api("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          input_path,
          output_path: (els.outputPath.value || "output_dataset").trim(),
          tmp_path: (els.tmpPath.value || "").trim(),
          config_yaml: els.configYaml.value,
        }),
      });
      setPill("running", data.youtube ? "youtube" : "running");
      els.runHint.textContent = data.youtube
        ? "youtube → 1 stream"
        : `${data.total} file(s)`;
      startPolling();
    } catch (err) {
      setRunning(false);
      setDownloading(false);
      setPill("error", "error");
      setProgress(0, "Failed to start");
      els.log.textContent = `[CleanWave] ERROR: ${err.message}\n`;
    }
  }

  // Events
  els.btnLoad.addEventListener("click", () => {
    loadConfig().catch((e) => {
      els.configStatus.textContent = e.message;
    });
  });
  els.btnSave.addEventListener("click", saveConfig);
  els.btnRun.addEventListener("click", runPipeline);
  if (els.btnYoutube) {
    els.btnYoutube.addEventListener("click", () => {
      fetchYoutube().catch((e) => {
        if (els.youtubeInfo) els.youtubeInfo.textContent = e.message;
      });
    });
  }
  if (els.youtubeUrl) {
    els.youtubeUrl.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        fetchYoutube();
      }
    });
  }
  els.btnClearLog.addEventListener("click", () => {
    logClearedAt = (els.log.textContent || "").length + logClearedAt;
    // better: snapshot current full log length via status next poll
    api("/api/status")
      .then((s) => {
        logClearedAt = (s.log || "").length;
        lastLogLen = 0;
        els.log.textContent = "";
      })
      .catch(() => {
        els.log.textContent = "";
        lastLogLen = 0;
      });
  });

  els.wavSelect.addEventListener("change", () => {
    selectAudio(els.wavSelect.value, currentOutput);
  });

  els.fileInput.addEventListener("change", () => {
    uploadFiles(els.fileInput.files);
  });

  ["dragenter", "dragover"].forEach((ev) => {
    els.uploadZone.addEventListener(ev, (e) => {
      e.preventDefault();
      els.uploadZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    els.uploadZone.addEventListener(ev, (e) => {
      e.preventDefault();
      els.uploadZone.classList.remove("dragover");
    });
  });
  els.uploadZone.addEventListener("drop", (e) => {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length) uploadFiles(files);
  });

  // Tab indent in YAML editor
  els.configYaml.addEventListener("keydown", (e) => {
    if (e.key !== "Tab") return;
    e.preventDefault();
    const start = els.configYaml.selectionStart;
    const end = els.configYaml.selectionEnd;
    const v = els.configYaml.value;
    els.configYaml.value = v.slice(0, start) + "  " + v.slice(end);
    els.configYaml.selectionStart = els.configYaml.selectionEnd = start + 2;
  });

  // Boot
  loadConfig()
    .then(() => loadResults(els.outputPath.value))
    .catch(() => {});
  setPill("idle", "idle");
  setProgress(0, "Ready");
})();
