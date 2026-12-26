(() => {
  "use strict";

  const state = {
    serverState: null,
    sessions: [],
    results: [],
    selectedSession: null,
    sessionImages: [],
    scanResult: null,
    galleryFilter: "all",
    selectedResultName: null,
    selectedResult: null,
    diagMode: "residual_field",
    tableFilter: "all",
    activeJobId: null,
    jobPollTimer: null,
    capturePollTimer: null,
    captureMode: "manual",
    captureRunning: false,
    captureAutoPaused: false,
    captureSession: null,
    captureLastSaved: "",
    captureSavedCount: 0,
    exposureDebounce: null,
    camParamsInitialized: false,
    splitImg: null,
    splitRatio: 0.5,
    barHitboxes: [],
    modalCtx: null,
    handEyeResult: null,
  };

  const $ = (id) => document.getElementById(id);

  function toast(message, kind = "ok") {
    const region = $("toast-region");
    const el = document.createElement("div");
    el.className = "toast";
    el.dataset.state = kind;
    el.textContent = message;
    region.appendChild(el);
    setTimeout(() => el.remove(), 3600);
  }

  async function api(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  function fmt(num, digits = 3) {
    if (typeof num !== "number" || !Number.isFinite(num)) return "—";
    return num.toFixed(digits);
  }

  // -------------------------------------------------------------------------
  // Tab Navigation
  // -------------------------------------------------------------------------
  function switchTab(tabName) {
    document.querySelectorAll("[data-cal-tab]").forEach((el) => {
      el.classList.toggle("active", el.dataset.calTab === tabName);
    });
    document.querySelectorAll(".cal-pane").forEach((pane) => {
      const match = pane.id === `pane-${tabName}`;
      pane.hidden = !match;
      pane.classList.toggle("active", match);
    });
    if (tabName === "intrinsic" && state.selectedResult) {
      renderPerViewErrorChart();
      renderDistortionCurve();
      drawSplitCompare();
    }
  }

  document.querySelectorAll("[data-cal-tab]").forEach((el) => {
    el.addEventListener("click", () => switchTab(el.dataset.calTab));
  });

  // -------------------------------------------------------------------------
  // State & Config Banner
  // -------------------------------------------------------------------------
  function renderStateBanner() {
    const st = state.serverState;
    if (!st) return;
    const bins = st.binaries || {};
    const setPill = (pillId, textId, ok, okText, badText) => {
      $(pillId).dataset.state = ok ? "ok" : "bad";
      $(textId).textContent = ok ? okText : badText;
    };
    setPill("bin-calibrator-pill", "bin-calibrator-text", Boolean(bins.camera_calibrator), "就绪", "未编译");
    setPill("bin-handeye-pill", "bin-handeye-text", Boolean(bins.hand_eye_calibrator), "就绪", "未编译");

    const cfg = st.camera_config || {};
    $("cfg-path").textContent = cfg.path || "config/camera_config.yaml";
    $("active-cam-name").textContent = cfg.camera_name || "unknown";
    const cal = cfg.calibration;
    if (cal) {
      setPill("active-config-pill", "active-config-text", true, `${cal.image_width}×${cal.image_height}`, "缺失");
      $("cfg-resolution").textContent = `${cal.image_width} × ${cal.image_height}`;
      const km = cal.camera_matrix || [];
      if (km.length === 3) {
        $("cfg-focal").textContent = `${fmt(km[0][0], 2)} / ${fmt(km[1][1], 2)}`;
        $("cfg-pp").textContent = `${fmt(km[0][2], 2)} / ${fmt(km[1][2], 2)}`;
      }
      const dc = cal.distortion_coefficients || [];
      $("cfg-dist").textContent = dc.map((v) => fmt(v, 4)).join(", ");
      const tbc = cal.T_barrel_camera;
      const health = cfg.extrinsics_health;
      if (tbc && health) {
        const rpy = health.install_rpy_deg || [0, 0, 0];
        const t = tbc.translation || [0, 0, 0];
        $("cfg-extrinsics").textContent =
          `${health.valid ? "SO(3) OK" : "INVALID"} · RPY[${rpy.map((v) => fmt(v, 2)).join(",")}]° · T[${t.map((v) => fmt(v, 4)).join(",")}]m`;
        syncExtrinsicEditorFromConfig(tbc, health);
      } else {
        $("cfg-extrinsics").textContent = "未配置 T_barrel_camera";
      }
    } else {
      setPill("active-config-pill", "active-config-text", false, "就绪", "未标定");
      $("cfg-resolution").textContent = "未配置";
      $("cfg-focal").textContent = "—";
      $("cfg-pp").textContent = "—";
      $("cfg-dist").textContent = "—";
      $("cfg-extrinsics").textContent = "—";
    }

    renderCaptureStatus(st.capture);
    if (!state.camParamsInitialized) {
      state.camParamsInitialized = true;
      const initExp = st.capture?.running
        ? st.capture.exposure_ms
        : (cfg.exposure_ms ?? 0.8);
      const initGain = st.capture?.running
        ? st.capture.gain
        : (cfg.gain ?? 16.0);
      syncCamParamInputs(initExp, initGain);
      if (st.capture?.mode) {
        setCaptureModeUI(st.capture.mode);
      }
      if (st.capture?.running) {
        ensureCapturePolling();
      }
    }
  }

  function syncCamParamInputs(exposureMs, gainDb) {
    if (typeof exposureMs === "number" && Number.isFinite(exposureMs)) {
      $("captureExposureInput").value = fmt(exposureMs, 2);
      $("captureExposureRange").value = String(Math.max(0.1, Math.min(30, exposureMs)));
    }
    if (typeof gainDb === "number" && Number.isFinite(gainDb)) {
      $("captureGainInput").value = fmt(gainDb, 1);
      $("captureGainRange").value = String(Math.max(0, Math.min(24, gainDb)));
    }
  }

  function setCaptureModeUI(mode) {
    state.captureMode = mode === "auto" ? "auto" : "manual";
    $("modeManualBtn").classList.toggle("active", state.captureMode === "manual");
    $("modeAutoBtn").classList.toggle("active", state.captureMode === "auto");
    $("autoControls").hidden = state.captureMode !== "auto";
    $("snapPhotoBtn").textContent =
      state.captureMode === "manual" ? "拍照 (Space)" : "立即补拍 (Space)";
  }

  function triggerShutterFlash() {
    const flash = $("shutterFlash");
    flash.classList.add("flash");
    requestAnimationFrame(() => {
      requestAnimationFrame(() => flash.classList.remove("flash"));
    });
  }

  function updateLastShotPreview(session, filename, savedCount) {
    const strip = $("lastShotStrip");
    if (!session || !filename) {
      strip.hidden = true;
      return;
    }
    const url = `/api/calibration/sessions/${encodeURIComponent(session)}/image/${encodeURIComponent(filename)}?t=${Date.now()}`;
    $("lastShotThumb").src = url;
    $("lastShotName").textContent = `${session} / ${filename}`;
    $("lastShotDetail").textContent = `当前会话累计 ${savedCount} 张 · 点击可查看大图`;
    strip.hidden = false;
  }

  function renderCaptureStatus(cap) {
    if (!cap) return;
    const prevRunning = state.captureRunning;
    const prevSavedCount = state.captureSavedCount;
    const running = Boolean(cap.running);
    state.captureRunning = running;
    state.captureAutoPaused = Boolean(cap.auto_paused);
    state.captureSession = cap.session || state.captureSession;
    state.captureSavedCount = Number(cap.saved_count || 0);
    const prevLastSaved = state.captureLastSaved;
    if (cap.last_saved) {
      state.captureLastSaved = cap.last_saved;
    }

    const mode = cap.mode || state.captureMode;
    if (running) {
      setCaptureModeUI(mode);
    }

    const badge = $("capture-status-badge");
    badge.dataset.state = running ? (mode === "auto" && !cap.auto_paused ? "active" : "ok") : "idle";
    badge.textContent = running
      ? mode === "auto"
        ? cap.auto_paused ? "AUTO · PAUSED" : `AUTO · ${cap.fps} FPS`
        : "MANUAL · LIVE"
      : "OFFLINE";

    $("startCaptureBtn").disabled = running || !state.serverState?.binaries?.camera_capture;
    $("stopCaptureBtn").disabled = !running;
    $("snapPhotoBtn").disabled = !running;
    $("pauseAutoBtn").disabled = !running || mode !== "auto";
    $("pauseAutoBtn").textContent = cap.auto_paused ? "继续自动拍" : "暂停自动拍";
    $("captureSavedCounter").innerHTML = `已拍 <b>${state.captureSavedCount}</b> 张`;

    const stage = $("captureLiveStage");
    stage.dataset.running = running ? "true" : "false";
    const img = $("captureStreamImg");
    const placeholder = $("capturePlaceholder");
    if (running) {
      placeholder.hidden = true;
      img.hidden = false;
      if (!prevRunning || !img.src || img.src.endsWith("#stopped")) {
        img.src = `/api/calibration/capture/stream?t=${Date.now()}`;
      }
      const resText = cap.frame_width > 0 ? `${cap.frame_width}×${cap.frame_height}` : "连接相机中…";
      const fpsText = cap.camera_fps > 0 ? `${fmt(cap.camera_fps, 1)} FPS` : "";
      $("captureHudLeft").textContent = `${mode.toUpperCase()} · ${resText} ${fpsText}`.trim();
      $("captureHudRight").textContent = `EXP ${fmt(cap.exposure_ms, 2)} ms · GAIN ${fmt(cap.gain, 1)} dB`;
      const expHint = cap.exposure_supported === false ? "（当前驱动不支持在线调曝光）" : "";
      $("captureStatusNote").textContent =
        `实时会话 ${cap.session || "(创建中)"} · ${mode === "manual" ? "手动快门模式，按 Space 或点击「拍照」保存原图" : `自动连拍 ${fmt(cap.fps, 1)} FPS`}${expHint}`;
    } else {
      img.hidden = true;
      img.removeAttribute("src");
      placeholder.hidden = false;
      $("captureHudLeft").textContent = "STANDBY";
      $("captureHudRight").textContent = "EXP — · GAIN —";
    }

    if (cap.session && cap.last_saved && (cap.last_saved !== prevLastSaved || state.captureSavedCount !== prevSavedCount)) {
      if (state.captureSavedCount > prevSavedCount && running) {
        triggerShutterFlash();
      }
      updateLastShotPreview(cap.session, cap.last_saved, state.captureSavedCount);
      if (state.selectedSession === cap.session) {
        loadSessionImages(cap.session);
      }
    }
  }

  function ensureCapturePolling() {
    if (state.capturePollTimer) return;
    state.capturePollTimer = setInterval(async () => {
      try {
        const res = await api("/api/calibration/capture/status");
        const prevCount = state.captureSavedCount;
        renderCaptureStatus(res.capture);
        if (res.capture?.session && res.capture.session !== state.selectedSession && res.capture.saved_count > 0 && prevCount === 0) {
          const sess = await api("/api/calibration/sessions");
          state.sessions = sess.sessions || [];
          renderSessionList();
        }
        if (!res.capture?.running) {
          clearInterval(state.capturePollTimer);
          state.capturePollTimer = null;
          await refreshAll();
        }
      } catch (_err) {
        // Ignore transient poll errors while restarting server.
      }
    }, 600);
  }

  async function refreshAll() {
    try {
      const [st, sess, res] = await Promise.all([
        api("/api/calibration/state"),
        api("/api/calibration/sessions"),
        api("/api/calibration/results"),
      ]);
      state.serverState = st;
      state.sessions = sess.sessions || [];
      state.results = res.results || [];
      renderStateBanner();
      renderSessionList();
      renderResultList();
      renderHistoryTable();

      if (!state.selectedSession && state.sessions.length > 0) {
        await selectSession(state.sessions[0].name);
      } else if (state.selectedSession) {
        await loadSessionImages(state.selectedSession);
      }

      if (!state.selectedResultName && state.results.length > 0) {
        await selectResult(state.results[0].name);
      }
    } catch (err) {
      toast(`加载状态失败: ${err.message}`, "bad");
    }
  }

  // -------------------------------------------------------------------------
  // Dataset Sessions, Upload & Hardware Capture
  // -------------------------------------------------------------------------
  function renderSessionList() {
    const list = $("sessionList");
    const runSelect = $("runSessionSelect");
    const heSelect = $("heSessionSelect");
    list.innerHTML = "";
    runSelect.innerHTML = "";
    heSelect.innerHTML = "";

    if (state.sessions.length === 0) {
      list.innerHTML = '<div class="empty-hint">calibration_images/ 下暂无会话，请采图或拖拽上传</div>';
      return;
    }

    state.sessions.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "list-row" + (s.name === state.selectedSession ? " active" : "");
      btn.innerHTML = `
        <div>
          <strong>${s.name}</strong>
          <small>${s.image_count} 张图像${s.has_poses ? " · 含 poses.txt" : ""}</small>
        </div>
        <span class="badge" data-state="${s.image_count >= 20 ? "ok" : "warn"}">${s.image_count}</span>
      `;
      btn.addEventListener("click", () => selectSession(s.name));
      list.appendChild(btn);

      const opt = document.createElement("option");
      opt.value = s.name;
      opt.textContent = `${s.name} (${s.image_count} 张)`;
      runSelect.appendChild(opt);

      const heOpt = document.createElement("option");
      heOpt.value = s.name;
      heOpt.textContent = `${s.name} (${s.image_count} 张${s.has_poses ? " · poses.txt" : " · 无姿态"})`;
      heSelect.appendChild(heOpt);
    });

    if (state.selectedSession) {
      runSelect.value = state.selectedSession;
      heSelect.value = state.selectedSession;
    }
  }

  async function selectSession(name) {
    state.selectedSession = name;
    state.scanResult = null;
    $("runSessionSelect").value = name;
    $("heSessionSelect").value = name;
    $("scanSessionBtn").disabled = false;
    $("goCalibrateBtn").disabled = false;
    renderSessionList();
    renderScanMetrics(null);
    await loadSessionImages(name);
  }

  async function loadSessionImages(name) {
    try {
      const data = await api(`/api/calibration/sessions/${encodeURIComponent(name)}/images`);
      state.sessionImages = data.images || [];
      renderGallery();
    } catch (err) {
      toast(`读取会话图像失败: ${err.message}`, "bad");
    }
  }

  function renderGallery() {
    const grid = $("thumbGrid");
    const scanByFile = new Map();
    if (state.scanResult && Array.isArray(state.scanResult.images)) {
      state.scanResult.images.forEach((im) => scanByFile.set(im.file, im));
    }

    const filtered = state.sessionImages.filter((filename) => {
      if (state.galleryFilter === "all") return true;
      const info = scanByFile.get(filename);
      if (!info) return true;
      return state.galleryFilter === "passed" ? info.quality_passed : !info.quality_passed;
    });

    $("galleryCount").textContent = `${filtered.length} / ${state.sessionImages.length} 张`;
    grid.innerHTML = "";
    if (filtered.length === 0) {
      grid.innerHTML = '<div class="empty-hint">当前筛选条件下没有图像</div>';
      return;
    }

    const maxRender = Math.min(filtered.length, 160);
    for (let i = 0; i < maxRender; i++) {
      const filename = filtered[i];
      const info = scanByFile.get(filename);
      const card = document.createElement("div");
      card.className = "thumb-card";
      if (info) {
        card.dataset.status = info.quality_passed ? "passed" : "rejected";
      }
      const imgUrl = `/api/calibration/sessions/${encodeURIComponent(state.selectedSession)}/image/${encodeURIComponent(filename)}`;
      const tag = info
        ? info.quality_passed
          ? `S:${fmt(info.sharpness, 1)}`
          : info.detected
          ? "质检未过"
          : "未检出"
        : "";
      card.innerHTML = `
        <img src="${imgUrl}" loading="lazy" alt="${filename}" />
        <button type="button" class="thumb-del" title="删除该帧">×</button>
        <div class="thumb-meta"><span>${filename}</span><span>${tag}</span></div>
      `;
      card.querySelector(".thumb-del").addEventListener("click", async (ev) => {
        ev.stopPropagation();
        await deleteSessionImage(filename);
      });
      card.addEventListener("click", () => {
        const caption = info
          ? `detected=${info.detected} · quality=${info.quality_passed} · sharpness=${fmt(info.sharpness, 2)} px · contrast=${fmt(info.contrast, 1)} · area=${fmt(info.board_area_ratio * 100, 2)}%${info.reason ? " · " + info.reason : ""}`
          : `${state.selectedSession} / ${filename}`;
        openModal(filename, imgUrl, caption, { session: state.selectedSession, filename });
      });
      grid.appendChild(card);
    }
  }

  async function deleteSessionImage(filename) {
    if (!state.selectedSession) return;
    try {
      await api(
        `/api/calibration/sessions/${encodeURIComponent(state.selectedSession)}/image/${encodeURIComponent(filename)}`,
        { method: "DELETE" }
      );
      toast(`已删除 ${filename}`);
      await loadSessionImages(state.selectedSession);
      const sess = await api("/api/calibration/sessions");
      state.sessions = sess.sessions || [];
      renderSessionList();
    } catch (err) {
      toast(`删除失败: ${err.message}`, "bad");
    }
  }

  document.querySelectorAll("#galleryFilter .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#galleryFilter .pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.galleryFilter = btn.dataset.filter;
      renderGallery();
    });
  });

  // Upload handlers
  async function uploadFiles(fileList) {
    if (!fileList || fileList.length === 0) return;
    const form = new FormData();
    const sessionInput = $("uploadSessionName").value.trim();
    if (sessionInput) form.append("session", sessionInput);
    Array.from(fileList).forEach((f) => form.append("files", f));
    try {
      const res = await api("/api/calibration/sessions/upload", {
        method: "POST",
        body: form,
      });
      toast(`已上传 ${res.saved_count} 个文件到 ${res.session}`);
      $("uploadSessionName").value = "";
      const sess = await api("/api/calibration/sessions");
      state.sessions = sess.sessions || [];
      await selectSession(res.session);
    } catch (err) {
      toast(`上传失败: ${err.message}`, "bad");
    }
  }

  $("pickFilesBtn").addEventListener("click", () => $("uploadFileInput").click());
  $("uploadFileInput").addEventListener("change", (ev) => {
    uploadFiles(ev.target.files);
    ev.target.value = "";
  });
  const dropzone = $("uploadDropzone");
  dropzone.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dropzone.classList.remove("dragover");
    uploadFiles(ev.dataTransfer.files);
  });

  // Hardware Capture Controls (Live Preview, Manual/Auto Mode, Exposure/Gain)
  async function sendCaptureControl(updates, silent = false) {
    if (!state.captureRunning) return;
    try {
      const res = await api("/api/calibration/capture/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(updates),
      });
      renderCaptureStatus(res.capture);
    } catch (err) {
      if (!silent) toast(`下发相机参数失败: ${err.message}`, "bad");
    }
  }

  function scheduleExposureGainApply() {
    const exposure_ms = Number($("captureExposureInput").value);
    const gain = Number($("captureGainInput").value);
    if (!Number.isFinite(exposure_ms) || exposure_ms <= 0 || !Number.isFinite(gain) || gain < 0) {
      return;
    }
    if (!state.captureRunning) return;
    if (state.exposureDebounce) clearTimeout(state.exposureDebounce);
    state.exposureDebounce = setTimeout(() => {
      sendCaptureControl({ exposure_ms, gain }, false);
    }, 80);
  }

  $("captureGuideToggle").addEventListener("change", (ev) => {
    $("captureGuideOverlay").hidden = !ev.target.checked;
  });

  [$("modeManualBtn"), $("modeAutoBtn")].forEach((btn) => {
    btn.addEventListener("click", async () => {
      const nextMode = btn.dataset.capMode;
      setCaptureModeUI(nextMode);
      if (state.captureRunning) {
        await sendCaptureControl({ mode: nextMode, auto_paused: false });
        toast(`已切换为${nextMode === "manual" ? "手动拍照" : "自动连拍"}模式`);
      }
    });
  });

  $("captureFps").addEventListener("change", async () => {
    const fps = Number($("captureFps").value);
    if (state.captureRunning && Number.isFinite(fps) && fps > 0) {
      await sendCaptureControl({ fps });
    }
  });

  $("pauseAutoBtn").addEventListener("click", async () => {
    if (!state.captureRunning) return;
    const nextPaused = !state.captureAutoPaused;
    await sendCaptureControl({ auto_paused: nextPaused });
    toast(nextPaused ? "已暂停自动拍照（保持画面预览）" : "已恢复自动拍照");
  });

  $("captureExposureRange").addEventListener("input", (ev) => {
    $("captureExposureInput").value = fmt(Number(ev.target.value), 2);
    scheduleExposureGainApply();
  });
  $("captureExposureInput").addEventListener("change", (ev) => {
    const val = Number(ev.target.value);
    if (Number.isFinite(val) && val > 0) {
      $("captureExposureRange").value = String(Math.max(0.1, Math.min(30, val)));
      scheduleExposureGainApply();
    }
  });
  $("exposurePresets").querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const val = Number(btn.dataset.exp);
      $("captureExposureInput").value = fmt(val, 2);
      $("captureExposureRange").value = String(val);
      scheduleExposureGainApply();
    });
  });

  $("captureGainRange").addEventListener("input", (ev) => {
    $("captureGainInput").value = fmt(Number(ev.target.value), 1);
    scheduleExposureGainApply();
  });
  $("captureGainInput").addEventListener("change", (ev) => {
    const val = Number(ev.target.value);
    if (Number.isFinite(val) && val >= 0) {
      $("captureGainRange").value = String(Math.max(0, Math.min(24, val)));
      scheduleExposureGainApply();
    }
  });

  $("saveCamParamsBtn").addEventListener("click", async () => {
    const exposure_ms = Number($("captureExposureInput").value);
    const gain = Number($("captureGainInput").value);
    try {
      const res = await api("/api/calibration/capture/save-camera-params", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ exposure_ms, gain }),
      });
      state.serverState.camera_config = res.camera_config;
      renderStateBanner();
      toast(`已保存曝光 ${fmt(exposure_ms, 2)} ms / 增益 ${fmt(gain, 1)} dB 到 camera_config.yaml`);
    } catch (err) {
      toast(`保存相机参数失败: ${err.message}`, "bad");
    }
  });

  async function triggerManualSnap() {
    if (!state.captureRunning) return;
    const btn = $("snapPhotoBtn");
    btn.disabled = true;
    try {
      const res = await api("/api/calibration/capture/snap", { method: "POST" });
      triggerShutterFlash();
      renderCaptureStatus(res.capture);
      if (res.capture?.session) {
        if (state.selectedSession !== res.capture.session) {
          const sess = await api("/api/calibration/sessions");
          state.sessions = sess.sessions || [];
          await selectSession(res.capture.session);
        } else {
          await loadSessionImages(res.capture.session);
        }
      }
      toast(`已拍照: ${res.capture?.last_saved || "OK"}`);
    } catch (err) {
      toast(`拍照失败: ${err.message}`, "bad");
    } finally {
      btn.disabled = !state.captureRunning;
    }
  }

  $("snapPhotoBtn").addEventListener("click", triggerManualSnap);

  window.addEventListener("keydown", (ev) => {
    if (ev.code !== "Space" || !state.captureRunning) return;
    const tag = (ev.target && ev.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if ($("pane-dataset").hidden || !$("imageModal").hidden) return;
    ev.preventDefault();
    triggerManualSnap();
  });

  function openLastShotModal() {
    if (!state.captureSession || !state.captureLastSaved) return;
    const url = `/api/calibration/sessions/${encodeURIComponent(state.captureSession)}/image/${encodeURIComponent(state.captureLastSaved)}`;
    openModal(
      state.captureLastSaved,
      url,
      `${state.captureSession} / ${state.captureLastSaved}（刚拍摄原图）`,
      { session: state.captureSession, filename: state.captureLastSaved }
    );
  }

  $("lastShotThumb").addEventListener("click", openLastShotModal);
  $("viewLastShotBtn").addEventListener("click", openLastShotModal);
  $("deleteLastShotBtn").addEventListener("click", async () => {
    if (!state.captureSession || !state.captureLastSaved) return;
    const targetSession = state.captureSession;
    const targetFile = state.captureLastSaved;
    try {
      await api(
        `/api/calibration/sessions/${encodeURIComponent(targetSession)}/image/${encodeURIComponent(targetFile)}`,
        { method: "DELETE" }
      );
      toast(`已删除 ${targetFile}，可重新拍摄`);
      $("lastShotStrip").hidden = true;
      state.captureLastSaved = "";
      if (state.selectedSession === targetSession) {
        await loadSessionImages(targetSession);
      }
    } catch (err) {
      toast(`删除失败: ${err.message}`, "bad");
    }
  });

  $("startCaptureBtn").addEventListener("click", async () => {
    try {
      const fps = Number($("captureFps").value) || 1.0;
      const exposure_ms = Number($("captureExposureInput").value) || 0.8;
      const gain = Number($("captureGainInput").value);
      const res = await api("/api/calibration/capture/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: state.captureMode,
          fps,
          exposure_ms,
          gain: Number.isFinite(gain) ? gain : 16.0,
        }),
      });
      renderCaptureStatus(res.capture);
      if (res.capture?.session) {
        const sess = await api("/api/calibration/sessions");
        state.sessions = sess.sessions || [];
        await selectSession(res.capture.session);
      }
      toast(`相机预览已开启（${state.captureMode === "manual" ? "手动拍照" : "自动拍照"}模式）`);
      ensureCapturePolling();
    } catch (err) {
      toast(`打开相机失败: ${err.message}`, "bad");
    }
  });

  $("stopCaptureBtn").addEventListener("click", async () => {
    try {
      const res = await api("/api/calibration/capture/stop", { method: "POST" });
      renderCaptureStatus(res.capture);
      if (state.capturePollTimer) {
        clearInterval(state.capturePollTimer);
        state.capturePollTimer = null;
      }
      toast("已关闭相机预览");
      await refreshAll();
    } catch (err) {
      toast(`关闭相机失败: ${err.message}`, "bad");
    }
  });

  // ROS-style 4D Coverage Scan
  function setBar(barId, valId, fraction) {
    const pct = Math.max(0, Math.min(100, Math.round((fraction || 0) * 100)));
    const bar = $(barId);
    bar.style.width = `${pct}%`;
    bar.dataset.level = pct >= 75 ? "good" : pct >= 45 ? "mid" : "low";
    $(valId).textContent = `${pct}%`;
  }

  function drawScanHeatmap(scan) {
    const canvas = $("scanHeatmapCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#0c0e10";
    ctx.fillRect(0, 0, w, h);

    if (!scan || !scan.coverage) {
      ctx.fillStyle = "#5f6668";
      ctx.font = "12px monospace";
      ctx.textAlign = "center";
      ctx.fillText("点击「扫描当前会话」生成热力图", w / 2, h / 2);
      return;
    }

    const cov = scan.coverage;
    const cols = cov.grid_cols || 6;
    const rows = cov.grid_rows || 4;
    const counts = cov.grid_counts || [];
    const maxCount = Math.max(1, ...counts);
    const cellW = w / cols;
    const cellH = h / rows;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const count = counts[r * cols + c] || 0;
        const t = count / maxCount;
        ctx.fillStyle = `rgba(99, 196, 155, ${0.06 + t * 0.55})`;
        ctx.fillRect(c * cellW, r * cellH, cellW, cellH);
        ctx.strokeStyle = "#24282b";
        ctx.strokeRect(c * cellW, r * cellH, cellW, cellH);
        ctx.fillStyle = count > 0 ? "#d9dedc" : "#4b5154";
        ctx.font = "10px monospace";
        ctx.textAlign = "center";
        ctx.fillText(String(count), c * cellW + cellW / 2, r * cellH + cellH / 2 + 4);
      }
    }

    (scan.images || []).forEach((im) => {
      if (!im.quality_passed) return;
      const cx = im.center_x_norm * w;
      const cy = im.center_y_norm * h;
      const rad = Math.max(3, Math.min(11, Math.sqrt(im.board_area_ratio) * 32));
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, Math.PI * 2);
      ctx.strokeStyle = "#d6a34a";
      ctx.lineWidth = 1.4;
      ctx.stroke();
    });
  }

  function renderScanMetrics(scan) {
    if (!scan || !scan.coverage) {
      ["bar-x", "bar-y", "bar-size", "bar-skew"].forEach((id) => {
        $(id).style.width = "0%";
      });
      ["val-x", "val-y", "val-size", "val-skew"].forEach((id) => {
        $(id).textContent = "—";
      });
      $("scanCornerFlags").querySelectorAll(".corner-chip").forEach((el) => {
        el.dataset.ok = "false";
      });
      drawScanHeatmap(null);
      return;
    }
    const cov = scan.coverage;
    setBar("bar-x", "val-x", cov.x_progress);
    setBar("bar-y", "val-y", cov.y_progress);
    setBar("bar-size", "val-size", cov.size_progress);
    setBar("bar-skew", "val-skew", cov.skew_progress);

    const chips = $("scanCornerFlags").querySelectorAll(".corner-chip");
    (cov.corner_quadrants || [false, false, false, false]).forEach((ok, idx) => {
      if (chips[idx]) chips[idx].dataset.ok = ok ? "true" : "false";
    });
    $("scanSummaryText").textContent =
      `共 ${scan.discovered} 张 · 检出 ${scan.detected} · 质检通过 ${scan.quality_passed} · 分辨率 ${scan.image_width}×${scan.image_height} · 尺度比 ${fmt(cov.scale_ratio, 2)}x`;
    drawScanHeatmap(scan);
  }

  $("scanSessionBtn").addEventListener("click", async () => {
    if (!state.selectedSession) return;
    const btn = $("scanSessionBtn");
    btn.disabled = true;
    btn.textContent = "扫描中…";
    try {
      const res = await api(`/api/calibration/sessions/${encodeURIComponent(state.selectedSession)}/scan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          pattern: $("scanPattern").value,
          cols: Number($("scanCols").value),
          rows: Number($("scanRows").value),
          square_size: Number($("scanSquareSize").value),
        }),
      });
      state.scanResult = res.scan;
      renderScanMetrics(res.scan);
      renderGallery();
      // Sync parameters to Intrinsic tab too.
      $("runPattern").value = $("scanPattern").value;
      $("runCols").value = $("scanCols").value;
      $("runRows").value = $("scanRows").value;
      $("runSquareSize").value = $("scanSquareSize").value;
      toast("数据集预检完成");
    } catch (err) {
      toast(`扫描失败: ${err.message}`, "bad");
    } finally {
      btn.disabled = false;
      btn.textContent = "扫描当前会话";
    }
  });

  $("goCalibrateBtn").addEventListener("click", () => switchTab("intrinsic"));
  $("reloadSessionsBtn").addEventListener("click", refreshAll);
  $("refreshAllBtn").addEventListener("click", refreshAll);

  // -------------------------------------------------------------------------
  // Intrinsic Calibration Execution & Job Polling
  // -------------------------------------------------------------------------
  $("startCalibrationBtn").addEventListener("click", async () => {
    const session = $("runSessionSelect").value;
    if (!session) {
      toast("请先选择一个采图会话", "bad");
      return;
    }
    const payload = {
      session,
      pattern: $("runPattern").value,
      cols: Number($("runCols").value),
      rows: Number($("runRows").value),
      square_size: Number($("runSquareSize").value),
      max_views: Number($("runMaxViews").value),
      min_views: Number($("runMinViews").value),
      max_sharpness: Number($("runMaxSharpness").value),
      min_contrast: Number($("runMinContrast").value),
      min_area: Number($("runMinArea").value),
      bootstrap: Number($("runBootstrap").value),
      releasing_object: $("runReleasingObject").checked,
    };

    $("startCalibrationBtn").disabled = true;
    $("jobStatusBadge").dataset.state = "active";
    $("jobStatusBadge").textContent = "RUNNING";
    $("jobLogPre").textContent = "正在启动 camera_calibrator…\n";

    try {
      const res = await api("/api/calibration/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.activeJobId = res.job_id;
      pollJob(res.job_id);
    } catch (err) {
      $("startCalibrationBtn").disabled = false;
      $("jobStatusBadge").dataset.state = "bad";
      $("jobStatusBadge").textContent = "ERROR";
      $("jobLogPre").textContent = err.message;
      toast(`启动标定失败: ${err.message}`, "bad");
    }
  });

  function pollJob(jobId) {
    if (state.jobPollTimer) clearInterval(state.jobPollTimer);
    state.jobPollTimer = setInterval(async () => {
      try {
        const data = await api(`/api/calibration/jobs/${encodeURIComponent(jobId)}`);
        const job = data.job;
        const pre = $("jobLogPre");
        pre.textContent = (job.logs || []).join("\n") || "正在运行…";
        pre.scrollTop = pre.scrollHeight;

        if (job.status !== "running") {
          clearInterval(state.jobPollTimer);
          state.jobPollTimer = null;
          $("startCalibrationBtn").disabled = false;
          if (job.status === "completed") {
            $("jobStatusBadge").dataset.state = job.returncode === 0 ? "ok" : "warn";
            $("jobStatusBadge").textContent = job.returncode === 0 ? "PASS" : "FAIL";
            toast(`标定完成: ${job.result_name}`);
            const listRes = await api("/api/calibration/results");
            state.results = listRes.results || [];
            renderResultList();
            renderHistoryTable();
            if (job.result_name) {
              await selectResult(job.result_name);
            }
          } else {
            $("jobStatusBadge").dataset.state = "bad";
            $("jobStatusBadge").textContent = "FAILED";
            toast(`标定失败: ${job.error || "查看日志"}`, "bad");
          }
        }
      } catch (err) {
        clearInterval(state.jobPollTimer);
        state.jobPollTimer = null;
        $("startCalibrationBtn").disabled = false;
      }
    }, 600);
  }

  // -------------------------------------------------------------------------
  // Result Inspection & Interactive Diagnostics
  // -------------------------------------------------------------------------
  function renderResultList() {
    const list = $("resultList");
    list.innerHTML = "";
    if (state.results.length === 0) {
      list.innerHTML = '<div class="empty-hint">calibration_results/ 暂无结果</div>';
      return;
    }
    state.results.forEach((r) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "list-row" + (r.name === state.selectedResultName ? " active" : "");
      btn.innerHTML = `
        <div>
          <strong>${r.name}</strong>
          <small>RMS ${fmt(r.rms, 4)} px · CV ${fmt(r.cv_rms, 4)} px · ${r.used || 0} 帧${r.releasing_object ? " · RO" : ""}</small>
        </div>
        <span class="badge" data-state="${r.quality_passed ? "ok" : "bad"}">${r.quality_passed ? "PASS" : "FAIL"}</span>
      `;
      btn.addEventListener("click", () => selectResult(r.name));
      list.appendChild(btn);
    });
  }

  async function selectResult(name) {
    state.selectedResultName = name;
    renderResultList();
    try {
      const detail = await api(`/api/calibration/results/${encodeURIComponent(name)}`);
      state.selectedResult = detail;
      renderResultDetail();
    } catch (err) {
      toast(`加载标定结果失败: ${err.message}`, "bad");
    }
  }

  function renderResultDetail() {
    const detail = state.selectedResult;
    if (!detail) return;
    const report = detail.report || {};
    const cal = detail.calibration || {};
    const errs = report.errors_px || {};
    const counts = report.counts || {};
    const km = cal.camera_matrix || [[0, 0, 0], [0, 0, 0], [0, 0, 1]];
    const dc = cal.distortion_coefficients || [];
    const stds = report.analytic_intrinsic_std_deviations || [];

    $("detailResultTitle").textContent = `${detail.name} (${cal.image_width}×${cal.image_height})`;
    const badge = $("detailQualityBadge");
    badge.dataset.state = report.quality_passed ? "ok" : "bad";
    badge.textContent = report.quality_passed ? "QUALITY PASS" : "QUALITY FAIL";
    $("applyToConfigBtn").disabled = false;

    $("kpi-rms").textContent = `${fmt(errs.rms, 4)} px`;
    $("kpi-cv").textContent = `${fmt(errs.cross_validation_selected, 4)} px`;
    $("kpi-p95").textContent = `${fmt(errs.p95_per_view, 4)} px`;
    $("kpi-views").textContent = `${counts.used || 0} / ${counts.discovered || 0}`;
    $("kpi-model").textContent = report.model || "—";
    $("kpi-focal").textContent = `${fmt(km[0][0], 2)} / ${fmt(km[1][1], 2)}`;
    $("kpi-focal-std").textContent = stds.length >= 2 ? `std ±${fmt(stds[0], 2)} / ±${fmt(stds[1], 2)} px` : "—";
    $("kpi-pp").textContent = `${fmt(km[0][2], 2)} / ${fmt(km[1][2], 2)}`;
    const fov = report.fov_deg;
    $("kpi-fov").textContent = fov ? `FOV ${fmt(fov.horizontal, 1)}° × ${fmt(fov.vertical, 1)}°` : (stds.length >= 4 ? `std ±${fmt(stds[2], 2)} / ±${fmt(stds[3], 2)} px` : "—");

    $("detailCameraMatrix").textContent = km
      .map((row) => `- [${row.map((v) => fmt(v, 4)).join(", ")}]`)
      .join("\n");
    $("detailDistCoeffs").textContent = `[ ${dc.map((v) => fmt(v, 6)).join(", ")} ]`;

    const ro = report.releasing_object;
    $("detailRoInfo").textContent =
      ro && ro.enabled
        ? `Releasing-Object 已启用 · 标准平面 RMS: ${fmt(ro.standard_rms_px, 4)} px → RO RMS: ${fmt(ro.ro_rms_px, 4)} px · 最大板面形变: ${fmt(ro.max_board_deviation, 3)}`
        : "标准平面标定模式（勾选 Releasing-Object 可补偿标定板微弯）";

    const alerts = $("detailAlerts");
    alerts.innerHTML = "";
    (report.failures || []).forEach((f) => {
      const div = document.createElement("div");
      div.className = "alert-item bad";
      div.textContent = `FAIL: ${f}`;
      alerts.appendChild(div);
    });
    (report.warnings || []).forEach((w) => {
      const div = document.createElement("div");
      div.className = "alert-item";
      div.textContent = `WARN: ${w}`;
      alerts.appendChild(div);
    });

    // Diagnostic image switch
    if (!detail.diagnostics?.residual_field && state.diagMode === "residual_field") {
      state.diagMode = "coverage";
    }
    updateDiagView();
    renderPerViewErrorChart();
    renderImageReportTable();
    setupPreviewSelector();
  }

  function updateDiagView() {
    document.querySelectorAll("#diagViewSwitch .pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.diag === state.diagMode);
    });
    const detail = state.selectedResult;
    if (!detail) return;
    const img = $("diagImage");
    const canvas = $("distortionCurveCanvas");
    if (state.diagMode === "distortion_curve") {
      img.hidden = true;
      canvas.hidden = false;
      renderDistortionCurve();
    } else {
      canvas.hidden = true;
      img.hidden = false;
      const asset = state.diagMode === "residual_field" && detail.diagnostics?.residual_field
        ? "residual_field.png"
        : "coverage.png";
      img.src = `/api/calibration/results/${encodeURIComponent(detail.name)}/asset/${asset}`;
    }
  }

  document.querySelectorAll("#diagViewSwitch .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.diagMode = btn.dataset.diag;
      updateDiagView();
    });
  });

  function renderDistortionCurve() {
    const canvas = $("distortionCurveCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#101214";
    ctx.fillRect(0, 0, w, h);

    const detail = state.selectedResult;
    const curve = detail?.report?.distortion_curve || [];
    if (curve.length < 2) {
      ctx.fillStyle = "#6c7275";
      ctx.font = "12px monospace";
      ctx.textAlign = "center";
      ctx.fillText("该历史结果未记录径向畸变曲线，重新运行新版标定即可生成", w / 2, h / 2);
      return;
    }

    const pad = { l: 54, r: 22, t: 24, b: 34 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const ys = curve.map((p) => p.dr_px);
    const minY = Math.min(0, ...ys) * 1.15;
    const maxY = Math.max(0.5, ...ys, Math.abs(minY) * 0.25) * 1.15;
    const spanY = Math.max(1e-6, maxY - minY);

    // Zero baseline
    const zeroY = pad.t + ((maxY - 0) / spanY) * ph;
    ctx.strokeStyle = "#34393c";
    ctx.beginPath();
    ctx.moveTo(pad.l, zeroY);
    ctx.lineTo(pad.l + pw, zeroY);
    ctx.stroke();

    // Curve
    ctx.strokeStyle = "#d6a34a";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    curve.forEach((pt, idx) => {
      const x = pad.l + pt.r_norm * pw;
      const y = pad.t + ((maxY - pt.dr_px) / spanY) * ph;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Axes & labels
    ctx.strokeStyle = "#484e52";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.fillStyle = "#9aa0a2";
    ctx.font = "10px monospace";
    ctx.textAlign = "right";
    ctx.fillText(`${fmt(maxY, 1)} px`, pad.l - 6, pad.t + 8);
    ctx.fillText("0 px", pad.l - 6, zeroY + 3);
    ctx.fillText(`${fmt(minY, 1)} px`, pad.l - 6, pad.t + ph);
    ctx.textAlign = "center";
    ctx.fillText("归一化像面半径 r (0 = 主点, 1 = 图像最远角点)", pad.l + pw / 2, h - 10);
  }

  function renderPerViewErrorChart() {
    const canvas = $("perViewErrorCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#101214";
    ctx.fillRect(0, 0, w, h);
    state.barHitboxes = [];

    const detail = state.selectedResult;
    const images = (detail?.report?.images || []).filter(
      (im) => im.used && typeof im.reprojection_error_px === "number"
    );
    $("errorChartMeta").textContent = `${images.length} 个已用视角`;
    if (images.length === 0) return;

    const pad = { l: 44, r: 16, t: 18, b: 26 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const maxVal = Math.max(0.35, ...images.map((im) => im.reprojection_error_px)) * 1.1;
    const barW = pw / images.length;

    images.forEach((im, idx) => {
      const err = im.reprojection_error_px;
      const x = pad.l + idx * barW;
      const bh = (err / maxVal) * ph;
      const y = pad.t + ph - bh;
      ctx.fillStyle = err > 0.35 ? "#df6658" : err > 0.2 ? "#d6a34a" : "#63c49b";
      ctx.fillRect(x, y, Math.max(1.5, barW - 0.8), bh);
      state.barHitboxes.push({ x0: x, x1: x + barW, im });
    });

    // 0.35 px P95 gate line
    const gateY = pad.t + ph - (0.35 / maxVal) * ph;
    ctx.strokeStyle = "#df6658";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, gateY);
    ctx.lineTo(pad.l + pw, gateY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = "#3a4043";
    ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.fillStyle = "#9aa0a2";
    ctx.font = "10px monospace";
    ctx.textAlign = "right";
    ctx.fillText(`${fmt(maxVal, 2)}`, pad.l - 5, pad.t + 8);
    ctx.fillText("0.35", pad.l - 5, gateY + 3);
    ctx.fillText("0.00", pad.l - 5, pad.t + ph);
  }

  $("perViewErrorCanvas").addEventListener("click", (ev) => {
    const canvas = $("perViewErrorCanvas");
    const rect = canvas.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * canvas.width;
    const hit = state.barHitboxes.find((b) => x >= b.x0 && x <= b.x1);
    if (!hit) return;
    const im = hit.im;
    const session = state.selectedResult?.input_session;
    const bar = $("selectedFrameBar");
    bar.innerHTML = `<span><strong>${im.file}</strong> · 误差 ${fmt(im.reprojection_error_px, 4)} px · 清晰度 ${fmt(im.sharpness, 2)} px · 对比度 ${fmt(im.contrast, 1)} · 面积 ${fmt((im.board_area_ratio || 0) * 100, 2)}%</span>`;
    if (session) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "secondary";
      btn.textContent = "查看原图";
      btn.addEventListener("click", () => {
        const url = `/api/calibration/sessions/${encodeURIComponent(session)}/image/${encodeURIComponent(im.file)}`;
        openModal(im.file, url, bar.textContent, null);
      });
      bar.appendChild(btn);
    }
  });

  // Interactive Undistortion Split-View Slider
  function setupPreviewSelector() {
    const sel = $("previewImageSelect");
    const previews = state.selectedResult?.previews || [];
    sel.innerHTML = "";
    if (previews.length === 0) {
      state.splitImg = null;
      drawSplitCompare();
      return;
    }
    previews.forEach((name) => {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      sel.appendChild(opt);
    });
    loadSplitPreview(previews[0]);
  }

  function loadSplitPreview(filename) {
    if (!state.selectedResult || !filename) return;
    const img = new Image();
    img.onload = () => {
      state.splitImg = img;
      drawSplitCompare();
    };
    img.src = `/api/calibration/results/${encodeURIComponent(state.selectedResult.name)}/asset/undistorted_preview/${encodeURIComponent(filename)}`;
  }

  function drawSplitCompare() {
    const canvas = $("splitCompareCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#08090a";
    ctx.fillRect(0, 0, w, h);

    const img = state.splitImg;
    if (!img || !img.naturalWidth) {
      ctx.fillStyle = "#5f6668";
      ctx.font = "13px monospace";
      ctx.textAlign = "center";
      ctx.fillText("暂无去畸变对比预览图", w / 2, h / 2);
      return;
    }

    // undistorted_preview PNG is side-by-side hconcat(original, undistorted).
    const halfW = Math.floor(img.naturalWidth / 2);
    const srcH = img.naturalHeight;
    const scale = Math.min(w / halfW, h / srcH);
    const drawW = halfW * scale;
    const drawH = srcH * scale;
    const ox = (w - drawW) / 2;
    const oy = (h - drawH) / 2;
    const splitX = ox + drawW * state.splitRatio;

    // Left: original
    ctx.save();
    ctx.beginPath();
    ctx.rect(ox, oy, Math.max(0, splitX - ox), drawH);
    ctx.clip();
    ctx.drawImage(img, 0, 0, halfW, srcH, ox, oy, drawW, drawH);
    ctx.restore();

    // Right: undistorted
    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, oy, Math.max(0, ox + drawW - splitX), drawH);
    ctx.clip();
    ctx.drawImage(img, halfW, 0, halfW, srcH, ox, oy, drawW, drawH);
    ctx.restore();

    // Optional straightness inspection grid
    if ($("undistortGridToggle").checked) {
      ctx.strokeStyle = "rgba(114, 158, 255, 0.28)";
      ctx.lineWidth = 1;
      for (let i = 1; i < 8; i++) {
        const gx = ox + (drawW * i) / 8;
        ctx.beginPath();
        ctx.moveTo(gx, oy);
        ctx.lineTo(gx, oy + drawH);
        ctx.stroke();
      }
      for (let j = 1; j < 6; j++) {
        const gy = oy + (drawH * j) / 6;
        ctx.beginPath();
        ctx.moveTo(ox, gy);
        ctx.lineTo(ox + drawW, gy);
        ctx.stroke();
      }
    }

    // Split handle line
    ctx.strokeStyle = "#d6a34a";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(splitX, oy);
    ctx.lineTo(splitX, oy + drawH);
    ctx.stroke();
  }

  $("previewImageSelect").addEventListener("change", (ev) => loadSplitPreview(ev.target.value));
  $("splitSlider").addEventListener("input", (ev) => {
    state.splitRatio = Number(ev.target.value) / 100;
    drawSplitCompare();
  });
  $("undistortGridToggle").addEventListener("change", drawSplitCompare);

  let draggingSplit = false;
  const splitCanvas = $("splitCompareCanvas");
  const updateSplitFromPointer = (ev) => {
    const rect = splitCanvas.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
    state.splitRatio = ratio;
    $("splitSlider").value = String(Math.round(ratio * 100));
    drawSplitCompare();
  };
  splitCanvas.addEventListener("pointerdown", (ev) => {
    draggingSplit = true;
    updateSplitFromPointer(ev);
  });
  window.addEventListener("pointermove", (ev) => {
    if (draggingSplit) updateSplitFromPointer(ev);
  });
  window.addEventListener("pointerup", () => {
    draggingSplit = false;
  });

  // Per-Image Report Table
  function renderImageReportTable() {
    const tbody = $("imageReportBody");
    tbody.innerHTML = "";
    const detail = state.selectedResult;
    const rows = (detail?.report?.images || []).filter((im) => {
      if (state.tableFilter === "all") return true;
      return state.tableFilter === "used" ? im.used : !im.used;
    });
    const session = detail?.input_session;

    rows.forEach((im) => {
      const tr = document.createElement("tr");
      if (session) tr.className = "clickable";
      const statusText = im.used ? "USED" : im.detected ? "REJECTED" : "NOT FOUND";
      const statusState = im.used ? "ok" : "bad";
      tr.innerHTML = `
        <td>${im.file}</td>
        <td><span class="badge" data-state="${statusState}">${statusText}</span></td>
        <td>${typeof im.reprojection_error_px === "number" ? fmt(im.reprojection_error_px, 4) : "—"}</td>
        <td>${typeof im.sharpness === "number" ? fmt(im.sharpness, 2) : "—"}</td>
        <td>${typeof im.contrast === "number" ? fmt(im.contrast, 1) : "—"}</td>
        <td>${typeof im.board_area_ratio === "number" ? fmt(im.board_area_ratio * 100, 2) + "%" : "—"}</td>
        <td>${im.reason || ""}</td>
      `;
      if (session) {
        tr.addEventListener("click", () => {
          const url = `/api/calibration/sessions/${encodeURIComponent(session)}/image/${encodeURIComponent(im.file)}`;
          openModal(im.file, url, `${statusText} · ${im.reason || "reproj=" + fmt(im.reprojection_error_px, 4) + " px"}`, null);
        });
      }
      tbody.appendChild(tr);
    });
  }

  document.querySelectorAll("#tableFilter .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#tableFilter .pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.tableFilter = btn.dataset.tfilter;
      renderImageReportTable();
    });
  });

  // Apply selected intrinsics safely to config/camera_config.yaml
  $("applyToConfigBtn").addEventListener("click", async () => {
    if (!state.selectedResultName) return;
    if (!confirm(`确定将 ${state.selectedResultName} 的内参写入 config/camera_config.yaml 吗？\n（将自动备份原文件，并严格保留注释与 T_barrel_camera 外参）`)) {
      return;
    }
    try {
      const res = await api("/api/calibration/apply", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ result: state.selectedResultName }),
      });
      state.serverState.camera_config = res.camera_config;
      renderStateBanner();
      toast(`已安全写入内参 (${state.selectedResultName})，原配置已备份 .bak`);
    } catch (err) {
      toast(`写入配置失败: ${err.message}`, "bad");
    }
  });

  $("reloadResultsBtn").addEventListener("click", refreshAll);

  // -------------------------------------------------------------------------
  // Extrinsics: Hand-Eye Calibration & T_barrel_camera Editor
  // -------------------------------------------------------------------------
  function syncExtrinsicEditorFromConfig(tbc, health) {
    const rpy = health?.install_rpy_deg || [0, 0, 0];
    const t = tbc?.translation || [0, 0, 0];
    $("extRoll").value = fmt(rpy[0], 4);
    $("extPitch").value = fmt(rpy[1], 4);
    $("extYaw").value = fmt(rpy[2], 4);
    $("extTx").value = fmt(t[0], 5);
    $("extTy").value = fmt(t[1], 5);
    $("extTz").value = fmt(t[2], 5);
    updateExtrinsicPreview();
  }

  async function updateExtrinsicPreview() {
    try {
      const payload = {
        roll_deg: Number($("extRoll").value) || 0,
        pitch_deg: Number($("extPitch").value) || 0,
        yaw_deg: Number($("extYaw").value) || 0,
        translation: [
          Number($("extTx").value) || 0,
          Number($("extTy").value) || 0,
          Number($("extTz").value) || 0,
        ],
      };
      const res = await api("/api/calibration/extrinsics/compose", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      $("extSo3Badge").dataset.state = res.ok ? "ok" : "bad";
      $("extSo3Badge").textContent = res.ok
        ? `SO(3) OK · det=${fmt(res.determinant, 4)}`
        : "SO(3) INVALID";
      const lines = [
        "  T_barrel_camera:",
        "    rotation:",
        ...res.rotation.map(
          (row) => `      - [${row.map((v) => fmt(v, 8)).join(", ")}]`
        ),
        `    translation: [${res.translation.map((v) => fmt(v, 6)).join(", ")}]`,
      ];
      $("extPreviewYaml").textContent = lines.join("\n");
    } catch (err) {
      $("extPreviewYaml").textContent = err.message;
    }
  }

  ["extRoll", "extPitch", "extYaw", "extTx", "extTy", "extTz"].forEach((id) => {
    $(id).addEventListener("input", updateExtrinsicPreview);
  });

  $("resetNominalExtBtn").addEventListener("click", () => {
    const cfg = state.serverState?.camera_config;
    if (cfg?.calibration?.T_barrel_camera) {
      syncExtrinsicEditorFromConfig(cfg.calibration.T_barrel_camera, cfg.extrinsics_health);
      toast("已恢复为当前 YAML 外参值");
    }
  });

  $("saveExtrinsicsBtn").addEventListener("click", async () => {
    if (!confirm("确定将当前 T_barrel_camera 外参写入 config/camera_config.yaml 吗？\n（将自动备份并保留现有内参与注释）")) {
      return;
    }
    try {
      const res = await api("/api/calibration/extrinsics/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          roll_deg: Number($("extRoll").value) || 0,
          pitch_deg: Number($("extPitch").value) || 0,
          yaw_deg: Number($("extYaw").value) || 0,
          translation: [
            Number($("extTx").value) || 0,
            Number($("extTy").value) || 0,
            Number($("extTz").value) || 0,
          ],
        }),
      });
      state.serverState.camera_config = res.camera_config;
      renderStateBanner();
      toast("已安全保存 T_barrel_camera 到 config/camera_config.yaml");
    } catch (err) {
      toast(`保存外参失败: ${err.message}`, "bad");
    }
  });

  $("runHandEyeBtn").addEventListener("click", async () => {
    const session = $("heSessionSelect").value;
    if (!session) {
      toast("请选择包含 poses.txt 的会话目录", "bad");
      return;
    }
    const btn = $("runHandEyeBtn");
    btn.disabled = true;
    btn.textContent = "求解中…";
    try {
      const res = await api("/api/calibration/extrinsics/handeye", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session,
          pattern: $("hePattern").value,
          cols: Number($("heCols").value),
          rows: Number($("heRows").value),
          square_size: Number($("heSquareSize").value),
          min_views: Number($("heMinViews").value),
          method: $("heMethod").value,
        }),
      });
      const r = res.result;
      state.handEyeResult = r;
      $("handEyeResultBox").hidden = false;
      $("handEyeQualityBadge").dataset.state = r.quality_passed ? "ok" : "warn";
      $("handEyeQualityBadge").textContent = r.quality_passed ? "PASS" : "WARN";
      $("he-method").textContent = r.selected_method;
      $("he-views").textContent = `${r.used_samples} / ${r.total_samples} 帧 · PnP ${fmt(r.reprojection_rms_px, 3)} px`;
      $("he-rot-rms").textContent = `${fmt(r.board_rotation_rms_deg, 3)}°`;
      $("he-trans-rms").textContent = `${fmt(r.board_translation_rms_mm, 2)} mm`;
      $("he-cond").textContent = r.translation_condition_number > 0
        ? `cond=${fmt(r.translation_condition_number, 1)}`
        : "cond=∞";
      const warnBox = $("heWarnings");
      warnBox.innerHTML = "";
      (r.warnings || []).forEach((w) => {
        const div = document.createElement("div");
        div.className = "alert-item";
        div.textContent = `WARN: ${w}`;
        warnBox.appendChild(div);
      });
      toast(`手眼标定完成 (${r.selected_method})`);
    } catch (err) {
      toast(`手眼标定失败: ${err.message}`, "bad");
    } finally {
      btn.disabled = false;
      btn.textContent = "运行手眼外参标定";
    }
  });

  $("loadHandEyeToEditorBtn").addEventListener("click", () => {
    const r = state.handEyeResult;
    if (!r) return;
    $("extRoll").value = fmt(r.install_rpy_deg[0], 4);
    $("extPitch").value = fmt(r.install_rpy_deg[1], 4);
    $("extYaw").value = fmt(r.install_rpy_deg[2], 4);
    $("extTx").value = fmt(r.translation[0], 5);
    $("extTy").value = fmt(r.translation[1], 5);
    $("extTz").value = fmt(r.translation[2], 5);
    updateExtrinsicPreview();
    toast("已载入外参编辑器，确认后可保存到 YAML");
  });

  // -------------------------------------------------------------------------
  // Historical Results Table
  // -------------------------------------------------------------------------
  function renderHistoryTable() {
    const tbody = $("historyTableBody");
    tbody.innerHTML = "";
    state.results.forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${r.name}</td>
        <td><span class="badge" data-state="${r.quality_passed ? "ok" : "bad"}">${r.quality_passed ? "PASS" : "FAIL"}</span></td>
        <td>${r.model || "—"}</td>
        <td>${r.releasing_object ? "YES" : "NO"}</td>
        <td>${r.used || 0} / ${r.discovered || 0}</td>
        <td>${fmt(r.rms, 4)}</td>
        <td>${fmt(r.cv_rms, 4)}</td>
        <td>${fmt(r.p95, 4)}</td>
        <td>${fmt(r.fx, 2)} / ${fmt(r.fy, 2)}</td>
        <td>${fmt(r.cx, 2)} / ${fmt(r.cy, 2)}</td>
        <td><button type="button" class="secondary">详情</button></td>
      `;
      tr.querySelector("button").addEventListener("click", async () => {
        await selectResult(r.name);
        switchTab("intrinsic");
      });
      tbody.appendChild(tr);
    });
  }

  $("refreshHistoryBtn").addEventListener("click", refreshAll);

  // -------------------------------------------------------------------------
  // Lightbox Modal
  // -------------------------------------------------------------------------
  function openModal(title, imgUrl, caption, deleteCtx) {
    state.modalCtx = deleteCtx;
    $("modalTitle").textContent = title;
    $("modalImg").src = imgUrl;
    $("modalCaption").textContent = caption || "";
    $("modalDeleteBtn").hidden = !deleteCtx;
    $("imageModal").hidden = false;
  }

  $("modalCloseBtn").addEventListener("click", () => {
    $("imageModal").hidden = true;
  });
  $("imageModal").addEventListener("click", (ev) => {
    if (ev.target === $("imageModal")) $("imageModal").hidden = true;
  });
  $("modalDeleteBtn").addEventListener("click", async () => {
    if (!state.modalCtx) return;
    const { filename } = state.modalCtx;
    $("imageModal").hidden = true;
    await deleteSessionImage(filename);
  });

  // Boot
  refreshAll();
})();
