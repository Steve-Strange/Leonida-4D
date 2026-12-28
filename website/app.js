/* ==========================================================================
   Leonida-4D Interactive Academic Project Page Logic
   Zero external dependencies; works offline (file://) and on GitHub Pages.
   ========================================================================== */
(function () {
  "use strict";

  /* ------------------------------------------------------------------------
     1. Toast Helper & Safe Clipboard Copy
     ------------------------------------------------------------------------ */
  const toastEl = document.getElementById("toast");
  let toastTimer = null;

  function showToast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 2200);
  }

  function copyText(text, btn, defaultLabel) {
    const onSuccess = () => {
      if (btn) {
        btn.classList.add("copied");
        btn.textContent = "Copied!";
        setTimeout(() => {
          btn.classList.remove("copied");
          btn.textContent = defaultLabel;
        }, 1800);
      }
      showToast("Copied to clipboard");
    };

    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(onSuccess).catch(() => fallbackCopy(text, onSuccess));
    } else {
      fallbackCopy(text, onSuccess);
    }
  }

  function fallbackCopy(text, cb) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      cb();
    } catch (_) {
      showToast("Select and press Ctrl+C to copy");
    }
    document.body.removeChild(ta);
  }

  /* ------------------------------------------------------------------------
     2. Theme Toggle (Light Editorial Default + Obsidian Dark Mode)
     ------------------------------------------------------------------------ */
  const htmlEl = document.documentElement;
  const themeToggle = document.getElementById("themeToggle");
  const themeIcon = document.getElementById("themeIcon");
  const themeLabel = document.getElementById("themeLabel");

  const SUN_SVG = '<circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/>';
  const MOON_SVG = '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>';

  function applyTheme(theme) {
    htmlEl.setAttribute("data-theme", theme);
    if (theme === "dark") {
      themeIcon.innerHTML = SUN_SVG;
      themeLabel.textContent = "Light";
    } else {
      themeIcon.innerHTML = MOON_SVG;
      themeLabel.textContent = "Dark";
    }
    try { localStorage.setItem("leonida4d-theme", theme); } catch (_) {}
  }

  try {
    const saved = localStorage.getItem("leonida4d-theme");
    if (saved === "dark" || saved === "light") applyTheme(saved);
  } catch (_) {}

  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const next = htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
    });
  }

  /* ------------------------------------------------------------------------
     3. Concise Bilingual Subtitle Toggle (EN primary + optional ZH subtitles)
     ------------------------------------------------------------------------ */
  const langToggle = document.getElementById("langToggle");
  if (langToggle) {
    langToggle.addEventListener("click", () => {
      const active = document.body.classList.toggle("show-zh");
      langToggle.classList.toggle("active", active);
      langToggle.setAttribute("aria-pressed", String(active));
      showToast(active ? "Chinese academic subtitles enabled" : "English-only academic view");
    });
  }

  /* ------------------------------------------------------------------------
     4. Interactive 8-Panel Multi-Modal Episode Player (Safe Everyday HOI)
     ------------------------------------------------------------------------ */
  const EPISODES = [
    {
      id: "EP03",
      shortTitle: "Phone Grasp & Selfie Duo",
      fullTitle: "EP03 \u00b7 Duo Phone Grasp & Hand-Near-Face Selfie HOI",
      subtitle: "34 frames · 1080p 8-panel synchronized MP4 · Fine hand-object grasp, skin-on-skin face proximity & bilateral L/R hand masks",
      src: "assets/videos/ep03_phone_grasp_selfie_duo_multimodal.mp4",
      fallbackImg: "assets/images/fig_bm03_closeup.png",
      fps: 10,
      frames: 34,
      status: "ready",
      segments: [
        { phase: "grasp_phone", label: "Grasp Phone", color: "#14b8a6", start: 0, end: 15, frames: 16, cmd: "START_SCENARIO(CELLPHONE_SELFIE)" },
        { phase: "selfie_pose", label: "Hold Selfie Pose", color: "#22c55e", start: 16, end: 33, frames: 18, cmd: "HOLD_SELFIE_POSE" }
      ]
    },
    {
      id: "EP04",
      shortTitle: "Neon Night Trio Social Dance",
      fullTitle: "EP04 \u00b7 Neon Night Three-Actor Social Dance & Gesture",
      subtitle: "32 frames · 1080p 8-panel synchronized MP4 · Low-light nocturnal RGB vs lighting-invariant diffuse albedo, 3-actor 12-part masks & multi-agent optical flow",
      src: "assets/videos/ep04_neon_night_trio_dance_multimodal.mp4",
      fallbackImg: "assets/images/fig_bm05_night.png",
      fps: 10,
      frames: 32,
      status: "ready",
      segments: [
        { phase: "dance_motion", label: "Trio Social Dance", color: "#38bdf8", start: 0, end: 31, frames: 32, cmd: "PLAY_CLIP(hiphop_m/f) + CELLPHONE_CAM" }
      ]
    },
    {
      id: "EP05",
      shortTitle: "Drink / Beverage Grasp & Sip",
      fullTitle: "EP05 \u00b7 Everyday Beverage Bottle Grasp, Lift & Sip (Upcoming Safe HOI)",
      subtitle: "Upcoming everyday HOI release · Cylindrical power-wrap grasp, mouth-proximity kinematics & counterfactual CAD can/bottle swap",
      src: "",
      fallbackImg: "assets/images/fig_bm01_exo.png",
      fps: 10,
      frames: 36,
      status: "planned",
      segments: [
        { phase: "reach_bottle", label: "Reach & Align", color: "#3b82f6", start: 0, end: 11, frames: 12, cmd: "EVERYDAY_HOI(REACH_BEVERAGE)" },
        { phase: "grasp_sip", label: "Cylindrical Grasp & Sip", color: "#10b981", start: 12, end: 35, frames: 24, cmd: "EVERYDAY_HOI(DRINK_SIP_HOLD)" }
      ]
    },
    {
      id: "EP06",
      shortTitle: "Everyday Tool / Object Carry",
      fullTitle: "EP06 \u00b7 Bimanual Everyday Tool & Box Carry Manipulation (Upcoming Safe HOI)",
      subtitle: "Upcoming everyday HOI release · Bimanual load-transfer, antipodal handle stabilization & Exact-SDF counterfactual CAD toolkit",
      src: "",
      fallbackImg: "assets/images/fig_bm06_flow.png",
      fps: 10,
      frames: 40,
      status: "planned",
      segments: [
        { phase: "approach_prop", label: "Approach & Acquire", color: "#f59e0b", start: 0, end: 13, frames: 14, cmd: "EVERYDAY_HOI(BIMANUAL_ACQUIRE)" },
        { phase: "carry_transfer", label: "Bimanual Carry & Place", color: "#8b5cf6", start: 14, end: 39, frames: 26, cmd: "EVERYDAY_HOI(BIMANUAL_CARRY_TOOL)" }
      ]
    }
  ];

  const selectorEl = document.getElementById("episodeSelector");
  const videoEl = document.getElementById("episodeVideo");
  const fallbackEl = document.getElementById("videoFallback");
  const fallbackImg = document.getElementById("fallbackImg");
  const fallbackTitle = document.getElementById("fallbackTitle");
  const fallbackDesc = document.getElementById("fallbackDesc");
  const fallbackPath = document.getElementById("fallbackPath");
  const epTitleEl = document.getElementById("epActiveTitle");
  const epSubEl = document.getElementById("epActiveSub");
  const segListEl = document.getElementById("segmentList");
  const segHintEl = document.getElementById("segInteractiveHint");

  let activeEpIdx = 0;
  let playbackRate = 1.0;

  function renderEpisodeCards() {
    if (!selectorEl) return;
    selectorEl.innerHTML = "";
    EPISODES.forEach((ep, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ep-card" + (idx === activeEpIdx ? " active" : "");
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", String(idx === activeEpIdx));
      const isReady = ep.status === "ready";
      const isPlanned = ep.status === "planned";
      const isPending = ep.status === "pending";
      const badgeCls = isPlanned ? "planned" : (isPending ? "pending" : "ready");
      const badgeTxt = isReady ? "READY \u00b7 1080p" : (isPlanned ? "UPCOMING \u00b7 SAFE" : (isPending ? "PENDING" : "LOADING..."));
      btn.innerHTML = `
        <div class="ep-card-top">
          <span class="ep-id">${ep.id}</span>
          <span class="ep-status ${badgeCls}">${badgeTxt}</span>
        </div>
        <div class="ep-title">${ep.shortTitle}</div>
        <div class="ep-meta num">${ep.frames} frames &middot; ${ep.segments.length} intent phase${ep.segments.length > 1 ? "s" : ""}</div>
      `;
      btn.addEventListener("click", () => selectEpisode(idx));
      selectorEl.appendChild(btn);
    });
  }

  function renderSegments(ep) {
    if (!segListEl) return;
    segListEl.innerHTML = "";
    ep.segments.forEach((seg, sIdx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "seg-chip";
      btn.dataset.start = String(seg.start);
      btn.dataset.end = String(seg.end);
      btn.innerHTML = `
        <div class="seg-chip-top">
          <span class="seg-phase"><i class="seg-dot" style="background:${seg.color}"></i>${sIdx + 1}. ${seg.label}</span>
          <span class="seg-frames">f${seg.start}&ndash;f${seg.end} (${seg.frames}f)</span>
        </div>
        <div class="seg-cmd">${seg.cmd}</div>
      `;
      btn.addEventListener("click", () => {
        if (ep.status !== "ready" || !videoEl) return;
        const targetSec = seg.start / ep.fps;
        if (isFinite(videoEl.duration) && videoEl.duration > 0) {
          videoEl.currentTime = Math.min(targetSec, Math.max(0, videoEl.duration - 0.05));
        } else {
          videoEl.currentTime = targetSec;
        }
        videoEl.play().catch(() => {});
        updateActiveSegmentHighlight();
      });
      segListEl.appendChild(btn);
    });
  }

  function updateActiveSegmentHighlight() {
    const ep = EPISODES[activeEpIdx];
    if (!ep || !videoEl || !segListEl) return;
    const curFrame = Math.floor(videoEl.currentTime * ep.fps);
    segListEl.querySelectorAll(".seg-chip").forEach((chip) => {
      const s = Number(chip.dataset.start);
      const e = Number(chip.dataset.end);
      chip.classList.toggle("playing", ep.status === "ready" && curFrame >= s && curFrame <= e);
    });
  }

  function selectEpisode(idx) {
    activeEpIdx = idx;
    const ep = EPISODES[idx];
    renderEpisodeCards();

    epTitleEl.textContent = ep.fullTitle;
    epSubEl.textContent = ep.subtitle;
    renderSegments(ep);

    if (ep.status !== "pending" && ep.status !== "planned" && ep.src) {
      fallbackEl.classList.remove("visible");
      videoEl.style.display = "block";
      if (videoEl.getAttribute("src") !== ep.src) {
        videoEl.src = ep.src;
        videoEl.load();
      }
      videoEl.playbackRate = playbackRate;
      segHintEl.textContent = "Click any mined intent phase below to seek directly to its starting frame";
    } else {
      videoEl.pause();
      videoEl.removeAttribute("src");
      videoEl.style.display = "none";
      fallbackImg.src = ep.fallbackImg;
      fallbackTitle.textContent = ep.status === "planned"
        ? `${ep.id}: Upcoming Safe Everyday HOI Episode (${ep.frames}f)`
        : `${ep.id}: Planned Multi-Modal Episode (${ep.frames}f)`;
      fallbackDesc.textContent = ep.status === "planned"
        ? "This safe everyday human-object interaction episode is scheduled in our upcoming public expansion alongside counterfactual CAD asset swaps."
        : "This episode's scene, intent phases, and control commands are ready. Dropping the rendered MP4 into the path below automatically activates playback.";
      fallbackPath.textContent = ep.src || "Upcoming safe everyday HOI expansion (restricted_combat_weapon excluded)";
      fallbackEl.classList.add("visible");
      segHintEl.textContent = "Safe everyday intent timeline schema ready — interactive seek activates upon video release";
    }
    updateActiveSegmentHighlight();
  }

  // Probe ready episodes via hidden <video preload="metadata"> (works offline over file:// and online)
  function probeEpisodes() {
    renderEpisodeCards();
    selectEpisode(0);

    EPISODES.forEach((ep, idx) => {
      if (!ep.src || ep.status === "planned") return;
      const probe = document.createElement("video");
      probe.preload = "metadata";
      probe.muted = true;
      probe.onloadedmetadata = () => {
        ep.status = "ready";
        renderEpisodeCards();
        if (idx === activeEpIdx) {
          fallbackEl.classList.remove("visible");
          videoEl.style.display = "block";
          updateActiveSegmentHighlight();
        }
        probe.removeAttribute("src");
      };
      probe.onerror = () => {
        ep.status = "pending";
        renderEpisodeCards();
        if (idx === activeEpIdx) {
          selectEpisode(idx);
        }
      };
      probe.src = ep.src;
    });
  }

  if (videoEl) {
    videoEl.addEventListener("timeupdate", updateActiveSegmentHighlight);
    videoEl.addEventListener("loadedmetadata", () => {
      const ep = EPISODES[activeEpIdx];
      if (ep) ep.status = "ready";
      renderEpisodeCards();
      videoEl.playbackRate = playbackRate;
      updateActiveSegmentHighlight();
    });
    videoEl.addEventListener("error", () => {
      const ep = EPISODES[activeEpIdx];
      if (ep && videoEl.getAttribute("src")) {
        ep.status = "pending";
        selectEpisode(activeEpIdx);
      }
    });
  }

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      playbackRate = parseFloat(btn.dataset.rate || "1");
      document.querySelectorAll(".speed-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (videoEl) videoEl.playbackRate = playbackRate;
    });
  });

  probeEpisodes();

  /* ------------------------------------------------------------------------
     5. Filterable Modality & Scene Explorer
     ------------------------------------------------------------------------ */
  const filterBar = document.getElementById("galleryFilters");
  const galleryCards = Array.from(document.querySelectorAll("#galleryGrid .gallery-card"));

  if (filterBar) {
    filterBar.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".filter-pill");
      if (!btn) return;
      const cat = btn.dataset.filter;
      filterBar.querySelectorAll(".filter-pill").forEach((b) => b.classList.toggle("active", b === btn));
      galleryCards.forEach((card) => {
        const show = cat === "all" || card.dataset.cat === cat;
        card.classList.toggle("hidden", !show);
      });
    });
  }

  /* ------------------------------------------------------------------------
     6. Architecture SVG Hover / Click Stage Synchronization
     ------------------------------------------------------------------------ */
  const archNodes = document.querySelectorAll(".arch-node");
  const stageCards = document.querySelectorAll("#archStages .stage-card");

  function highlightStage(stageIdx) {
    stageCards.forEach((card) => {
      card.classList.toggle("highlight", card.dataset.stageCard === String(stageIdx));
    });
  }

  archNodes.forEach((node) => {
    const idx = node.getAttribute("data-stage");
    node.addEventListener("mouseenter", () => highlightStage(idx));
    node.addEventListener("click", () => highlightStage(idx));
    node.addEventListener("mouseleave", () => stageCards.forEach((c) => c.classList.remove("highlight")));
  });

  /* ------------------------------------------------------------------------
     6B. Fine-Grained Contact Physics: Safe Everyday Before vs After SVG Chart
     ------------------------------------------------------------------------ */
  const contactChartHost = document.getElementById("chart-contact-qa");
  const contactModeBar = document.getElementById("contactChartMode");
  const contactChartLegend = document.getElementById("contactChartLegend");

  function setContactLegend(mode) {
    if (!contactChartLegend) return;
    if (mode === "canonical") {
      contactChartLegend.innerHTML = '<span><i style="background:var(--cyan)"></i>OBB Volume Tightness (&times; vs sphere)</span><span><i style="background:#10b981"></i>Normal Coherence (%)</span>';
    } else if (mode === "fingers") {
      contactChartLegend.innerHTML = '<span><i style="background:#f43f5e"></i>Before (Skeleton IK)</span><span><i style="background:#10b981"></i>After (+Exact-SDF Physics)</span><span><i style="background:transparent;border-top:2px dashed #10b981;height:0;width:14px;border-radius:0;"></i>5.0 mm Stable Threshold</span>';
    } else if (mode === "gravity") {
      contactChartLegend.innerHTML = '<span><i style="background:#f43f5e"></i>Before (Raw IK Drop Rate %)</span><span><i style="background:#10b981"></i>After (Stage-C Exact-SDF Drop Rate % &darr;)</span>';
    } else {
      contactChartLegend.innerHTML = '<span><i style="background:#f43f5e"></i>Before (Skeleton IK)</span><span><i style="background:#10b981"></i>After (+Exact-SDF Physics)</span>';
    }
  }

  function renderContactOverviewChart() {
    if (!contactChartHost) return;
    setContactLegend("overview");
    const panels = [
      {
        title: "Max Penetration (mm ↓)",
        maxY: 6.2,
        unit: " mm",
        digits: 2,
        items: [
          { label: "ep03 Phone", before: 4.89, after: 0.00 }
        ]
      },
      {
        title: "Pen. Volume & Verts (↓)",
        maxY: 9.2,
        unit: "",
        digits: 2,
        items: [
          { label: "Vol (cm³)", before: 0.48, after: 0.00 },
          { label: "Verts (/778)", before: 7.50, after: 0.00 }
        ]
      },
      {
        title: "Mean Fingertip Gap (mm ↓)",
        maxY: 35,
        unit: " mm",
        digits: 2,
        items: [
          { label: "CAD Phone", before: 28.72, after: 1.16 }
        ]
      },
      {
        title: "Stable Contact <5 mm (% ↑)",
        maxY: 118,
        unit: "%",
        digits: 0,
        items: [
          { label: "Frames (22f)", before: 0, after: 100 },
          { label: "Fingertips", before: 20, after: 100 }
        ]
      }
    ];

    const W = 1040;
    const H = 280;
    const gapX = 18;
    const panelW = (W - gapX * 3) / 4;
    const padT = 44;
    const padB = 46;
    const padL = 16;
    const padR = 16;
    const plotH = H - padT - padB;
    const plotW = panelW - padL - padR;

    let svgBody = "";
    panels.forEach((p, pi) => {
      const ox = pi * (panelW + gapX);
      svgBody += `<rect x="${ox.toFixed(1)}" y="4" width="${panelW.toFixed(1)}" height="${H - 8}" rx="10" fill="var(--bg-alt)" stroke="var(--border)" stroke-width="1"/>`;
      svgBody += `<text x="${(ox + panelW / 2).toFixed(1)}" y="26" text-anchor="middle" font-size="12" font-weight="700" fill="var(--text)">${p.title}</text>`;

      const baseY = padT + plotH;
      [0.33, 0.66, 1.0].forEach((frac) => {
        const gy = (baseY - plotH * frac).toFixed(1);
        svgBody += `<line x1="${(ox + padL).toFixed(1)}" y1="${gy}" x2="${(ox + panelW - padR).toFixed(1)}" y2="${gy}" stroke="var(--border)" stroke-dasharray="3 3" stroke-width="1"/>`;
      });
      svgBody += `<line x1="${(ox + padL).toFixed(1)}" y1="${baseY.toFixed(1)}" x2="${(ox + panelW - padR).toFixed(1)}" y2="${baseY.toFixed(1)}" stroke="var(--border-strong)" stroke-width="1.3"/>`;

      const groupW = plotW / p.items.length;
      const barW = p.items.length === 1 ? 36 : 24;
      const barGap = p.items.length === 1 ? 14 : 6;

      p.items.forEach((item, ii) => {
        const gx = ox + padL + ii * groupW;
        const startX = gx + (groupW - (barW * 2 + barGap)) / 2;

        const bH = Math.max(3, (item.before / p.maxY) * (plotH - 20));
        const aH = Math.max(3, (item.after / p.maxY) * (plotH - 20));
        const bY = baseY - bH;
        const aY = baseY - aH;

        const fmt = (v) => (p.digits === 0 ? `${Math.round(v)}%` : v.toFixed(p.digits));
        const bText = fmt(item.before);
        const aText = fmt(item.after);

        svgBody += `
          <rect class="chart-bar" x="${startX.toFixed(1)}" y="${bY.toFixed(1)}" width="${barW}" height="${bH.toFixed(1)}" rx="4" fill="#f43f5e">
            <title>${p.title} | ${item.label} Before (Skeleton IK): ${bText}${p.unit}</title>
          </rect>
          <text x="${(startX + barW / 2).toFixed(1)}" y="${(bY - 6).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#f43f5e" class="mono">${bText}</text>

          <rect class="chart-bar" x="${(startX + barW + barGap).toFixed(1)}" y="${aY.toFixed(1)}" width="${barW}" height="${aH.toFixed(1)}" rx="4" fill="#10b981">
            <title>${p.title} | ${item.label} After (+Exact-SDF): ${aText}${p.unit}</title>
          </rect>
          <text x="${(startX + barW + barGap + barW / 2).toFixed(1)}" y="${(aY - 6).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#10b981" class="mono">${aText}</text>

          <text x="${(gx + groupW / 2).toFixed(1)}" y="${(baseY + 19).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="650" fill="var(--text-secondary)">${item.label}</text>
        `;
      });
    });

    contactChartHost.innerHTML = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Before vs After Exact-SDF Physics QA 4-metric comparison for ep03 CAD Smartphone">${svgBody}</svg>`;
  }

  function renderContactFingersChart() {
    if (!contactChartHost) return;
    setContactLegend("fingers");
    const fingers = [
      { label: "Thumb", before: 1.47, after: 0.91 },
      { label: "Index", before: 27.23, after: 1.45 },
      { label: "Middle", before: 41.26, after: 1.10 },
      { label: "Ring", before: 35.91, after: 1.44 },
      { label: "Pinky", before: 37.73, after: 0.91 },
      { label: "5-Finger Mean", before: 28.72, after: 1.16 }
    ];
    const W = 1040, H = 280, padL = 56, padR = 24, padT = 30, padB = 46;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxY = 48;
    const yOf = (v) => padT + plotH * (1 - v / maxY);

    let body = "";
    [0, 5, 15, 30, 45].forEach((t) => {
      const y = yOf(t).toFixed(1);
      const isThresh = t === 5;
      body += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${isThresh ? "#10b981" : "var(--border)"}" stroke-dasharray="${isThresh ? "6 4" : "none"}" stroke-opacity="${isThresh ? "0.65" : "1"}" stroke-width="${isThresh ? "1.5" : "1"}"/>`;
      body += `<text x="${padL - 8}" y="${(Number(y) + 4).toFixed(1)}" text-anchor="end" font-size="11" font-weight="${isThresh ? "700" : "500"}" fill="${isThresh ? "#10b981" : "var(--text-muted)"}" class="mono">${t} mm</text>`;
    });

    const groupW = plotW / fingers.length;
    const barW = 36;
    const barGap = 10;
    fingers.forEach((f, idx) => {
      const gx = padL + idx * groupW;
      const sx = gx + (groupW - (barW * 2 + barGap)) / 2;
      const bY = yOf(f.before);
      const aY = yOf(f.after);
      const baseY = yOf(0);
      const bLblY = f.before < 4 ? (yOf(5) - 8) : (bY - 7);
      const aLblY = f.after < 4 ? (yOf(5) - 8) : (aY - 7);
      body += `
        <rect class="chart-bar" x="${sx.toFixed(1)}" y="${bY.toFixed(1)}" width="${barW}" height="${Math.max(3, baseY - bY).toFixed(1)}" rx="4" fill="#f43f5e">
          <title>ep03 Phone ${f.label} Before (Skeleton IK): ${f.before.toFixed(2)} mm</title>
        </rect>
        <text x="${(sx + barW / 2).toFixed(1)}" y="${bLblY.toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="#f43f5e" class="mono">${f.before.toFixed(2)}</text>

        <rect class="chart-bar" x="${(sx + barW + barGap).toFixed(1)}" y="${aY.toFixed(1)}" width="${barW}" height="${Math.max(4, baseY - aY).toFixed(1)}" rx="4" fill="#10b981">
          <title>ep03 Phone ${f.label} After (+Exact-SDF): ${f.after.toFixed(2)} mm</title>
        </rect>
        <text x="${(sx + barW + barGap + barW / 2).toFixed(1)}" y="${aLblY.toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="#10b981" class="mono">${f.after.toFixed(2)}</text>

        <text x="${(gx + groupW / 2).toFixed(1)}" y="${H - 16}" text-anchor="middle" font-size="12" font-weight="${idx === fingers.length - 1 ? "800" : "600"}" fill="var(--text-secondary)">${f.label}</text>
      `;
    });

    contactChartHost.innerHTML = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="ep03 Smartphone per-finger fingertip gap before vs after Exact-SDF optimization">${body}</svg>`;
  }

  function renderContactCanonicalChart() {
    if (!contactChartHost) return;
    setContactLegend("canonical");
    const objs = [
      { label: "ep03 Phone #1 (176.5×97.9×14.4 mm)", tighten: 233.1, coh: 99.90, detail: "248.4 cm³ · antipodal 0.995" },
      { label: "ep03 Phone #2 (107.3×71.4×60.4 mm)", tighten: 125.0, coh: 100.00, detail: "463.4 cm³ · TTC 0.048 s" },
      { label: "ep04 Handheld Prop (219.0×133.8×93.7 mm)", tighten: 21.1, coh: 99.99, detail: "2,746 cm³ · TTC 0.085 s" }
    ];
    const W = 1040, H = 260, padL = 295, padR = 165, padT = 20;
    const rowH = 74;
    const barMaxW = W - padL - padR;

    let body = "";
    objs.forEach((o, i) => {
      const y = padT + i * rowH;
      const tw = Math.max(12, (o.tighten / 250) * barMaxW);
      const cw = Math.max(12, (o.coh / 100) * barMaxW);
      body += `
        <text x="${padL - 14}" y="${y + 20}" text-anchor="end" font-size="12" font-weight="700" fill="var(--text)">${o.label}</text>
        <text x="${padL - 14}" y="${y + 38}" text-anchor="end" font-size="11" fill="var(--text-muted)" class="mono">${o.detail}</text>
        <rect x="${padL}" y="${y + 8}" width="${barMaxW}" height="15" rx="4" fill="var(--bg-muted)"/>
        <rect class="chart-bar" x="${padL}" y="${y + 8}" width="${tw.toFixed(1)}" height="15" rx="4" fill="var(--cyan)">
          <title>${o.label} — OBB Volume Tightness: ${o.tighten.toFixed(1)}× vs coarse sphere</title>
        </rect>
        <text x="${(padL + tw + 8).toFixed(1)}" y="${y + 20}" font-size="11.5" font-weight="700" fill="var(--cyan)" class="mono">${o.tighten.toFixed(1)}&times; tighter</text>

        <rect x="${padL}" y="${y + 29}" width="${barMaxW}" height="15" rx="4" fill="var(--bg-muted)"/>
        <rect class="chart-bar" x="${padL}" y="${y + 29}" width="${cw.toFixed(1)}" height="15" rx="4" fill="#10b981">
          <title>${o.label} — World Normal Coherence: ${(o.coh / 100).toFixed(4)}</title>
        </rect>
        <text x="${(padL + cw + 8).toFixed(1)}" y="${y + 41}" font-size="11.5" font-weight="700" fill="#10b981" class="mono">${(o.coh / 100).toFixed(4)} coh</text>
      `;
    });

    contactChartHost.innerHTML = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Canonical surface fusion tightness and normal coherence across safe everyday objects">${body}</svg>`;
  }

  function renderContactGravityChart() {
    if (!contactChartHost) return;
    setContactLegend("gravity");
    const items = [
      { label: "Slim Smartphone", sub: "Train", before: 93.2, after: 18.2, medAfter: "2.41 mm", rotAfter: "21.2\u00b0", fc: "0.0573" },
      { label: "Thick Action-Cam", sub: "Train", before: 100.0, after: 0.0, medAfter: "1.99 mm", rotAfter: "4.7\u00b0", fc: "0.1460" },
      { label: "Soda Can", sub: "Unseen", before: 100.0, after: 0.0, medAfter: "4.46 mm", rotAfter: "2.8\u00b0", fc: "0.1372" },
      { label: "Wide Mini-Tablet", sub: "Train", before: 22.7, after: 18.2, medAfter: "13.27 mm", rotAfter: "18.0\u00b0", fc: "0.0216" },
      { label: "Compact Tool Box", sub: "Unseen", before: 90.9, after: 9.1, medAfter: "2.42 mm", rotAfter: "20.1\u00b0", fc: "0.1269" },
      { label: "5-Obj Mean (440)", sub: "8.9\u00d7 \u2193", before: 81.4, after: 9.1, medAfter: "4.91 mm (494\u00d7)", rotAfter: "13.4\u00b0", fc: "0.0978" }
    ];

    const W = 1040, H = 292, padL = 56, padR = 24, padT = 32, padB = 56;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxY = 112;
    const yOf = (v) => padT + plotH * (1 - v / maxY);
    const baseY = yOf(0);

    let body = "";
    [0, 25, 50, 75, 100].forEach((t) => {
      const y = yOf(t).toFixed(1);
      body += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${t === 0 ? "var(--border-strong)" : "var(--border)"}" stroke-dasharray="${t === 0 ? "none" : "3 3"}" stroke-width="${t === 0 ? "1.4" : "1"}"/>`;
      body += `<text x="${padL - 8}" y="${(Number(y) + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="var(--text-muted)" class="mono">${t}%</text>`;
    });

    const groupW = plotW / items.length;
    const barW = 36;
    const barGap = 10;

    items.forEach((it, idx) => {
      const gx = padL + idx * groupW;
      const sx = gx + (groupW - (barW * 2 + barGap)) / 2;
      const isSummary = idx === items.length - 1;
      const isUnseen = it.sub === "Unseen";

      if (isSummary) {
        body += `<rect x="${(gx + 5).toFixed(1)}" y="${padT - 12}" width="${(groupW - 10).toFixed(1)}" height="${(baseY - padT + 60).toFixed(1)}" rx="8" fill="var(--emerald-soft)" stroke="rgba(5,150,105,0.28)" stroke-width="1"/>`;
      }

      const bH = Math.max(3, (it.before / maxY) * plotH);
      const aH = it.after === 0 ? 4 : Math.max(4, (it.after / maxY) * plotH);
      const bY = baseY - bH;
      const aY = baseY - aH;

      const tipInfo = `${it.label} (${it.sub}) | Drop Rate: ${it.before.toFixed(1)}% -> ${it.after.toFixed(1)}% | Median CoM@1s After: ${it.medAfter} | Rot Drift After: ${it.rotAfter} | Ferrari-Canny \u03b5(\u03bc=0.9): ${it.fc}`;

      body += `
        <rect class="chart-bar" x="${sx.toFixed(1)}" y="${bY.toFixed(1)}" width="${barW}" height="${bH.toFixed(1)}" rx="4" fill="#f43f5e">
          <title>Before (Raw IK) \u00b7 ${tipInfo}</title>
        </rect>
        <text x="${(sx + barW / 2).toFixed(1)}" y="${(bY - 6).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="#f43f5e" class="mono">${it.before.toFixed(1)}%</text>

        <rect class="chart-bar" x="${(sx + barW + barGap).toFixed(1)}" y="${aY.toFixed(1)}" width="${barW}" height="${aH.toFixed(1)}" rx="4" fill="#10b981">
          <title>After (Stage-C Exact-SDF) \u00b7 ${tipInfo}</title>
        </rect>
        <text x="${(sx + barW + barGap + barW / 2).toFixed(1)}" y="${(aY - 6).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="800" fill="#10b981" class="mono">${it.after.toFixed(1)}%</text>

        <text x="${(gx + groupW / 2).toFixed(1)}" y="${(baseY + 20).toFixed(1)}" text-anchor="middle" font-size="11.5" font-weight="${isSummary ? "800" : "650"}" fill="var(--text)">${it.label}</text>
        <text x="${(gx + groupW / 2).toFixed(1)}" y="${(baseY + 36).toFixed(1)}" text-anchor="middle" font-size="10.2" font-weight="700" fill="${isSummary ? "#10b981" : (isUnseen ? "var(--violet)" : "var(--text-muted)")}" class="mono">${it.sub}</text>
      `;
    });

    contactChartHost.innerHTML = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="SAPIEN 3.0.3 PhysX 440-rollout Free-Dynamics Gravity Drop Rate Before vs After across 5 counterfactual open-CAD objects">${body}</svg>`;
  }

  renderContactOverviewChart();

  if (contactModeBar) {
    contactModeBar.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".mode-pill");
      if (!btn) return;
      contactModeBar.querySelectorAll(".mode-pill").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      if (btn.dataset.mode === "fingers") renderContactFingersChart();
      else if (btn.dataset.mode === "canonical") renderContactCanonicalChart();
      else if (btn.dataset.mode === "gravity") renderContactGravityChart();
      else renderContactOverviewChart();
    });
  }

  /* ------------------------------------------------------------------------
     7. Five Quantitative Benchmarks Tabs + Interactive Client-Side SVG Charts
     ------------------------------------------------------------------------ */
  const benchTabs = document.querySelectorAll(".bench-tab");
  const benchPanes = document.querySelectorAll(".bench-pane");

  benchTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.bench;
      benchTabs.forEach((t) => {
        const isSel = t === tab;
        t.classList.toggle("active", isSel);
        t.setAttribute("aria-selected", String(isSel));
      });
      benchPanes.forEach((p) => p.classList.toggle("active", p.id === `pane-${target}`));
    });
  });

  // Render crisp interactive grouped SVG bar chart (zero external charting libs)
  function renderGroupedBarChart(containerId, config) {
    const host = document.getElementById(containerId);
    if (!host) return;

    const W = 980;
    const H = 260;
    const padL = 48;
    const padR = 16;
    const padT = 22;
    const padB = 46;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const { categories, series, minY, maxY, ticks, unit = "" } = config;
    const groupW = plotW / categories.length;
    const barGap = 4;
    const barW = Math.min(24, (groupW - 18) / series.length - barGap);

    const yOf = (v) => padT + plotH * (1 - (v - minY) / (maxY - minY));

    let gridSvg = "";
    ticks.forEach((t) => {
      const y = yOf(t).toFixed(1);
      gridSvg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-width="1"/>`;
      gridSvg += `<text x="${padL - 8}" y="${(Number(y) + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="var(--text-muted)" class="mono">${t}${unit}</text>`;
    });

    let barsSvg = "";
    categories.forEach((cat, ci) => {
      const gx = padL + ci * groupW;
      const totalBarsW = series.length * barW + (series.length - 1) * barGap;
      const startX = gx + (groupW - totalBarsW) / 2;

      series.forEach((s, si) => {
        const val = s.values[ci];
        const x = startX + si * (barW + barGap);
        const y = yOf(Math.max(minY, val));
        const h = Math.max(2, yOf(minY) - y);
        const label = `${cat} | ${s.name}: ${val}${unit}`;
        barsSvg += `
          <rect class="chart-bar" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${s.color}">
            <title>${label}</title>
          </rect>
        `;
      });

      const cx = (gx + groupW / 2).toFixed(1);
      barsSvg += `<text x="${cx}" y="${H - 18}" text-anchor="middle" font-size="11" font-weight="600" fill="var(--text-secondary)">${cat}</text>`;
    });

    host.innerHTML = `
      <svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${config.ariaLabel}">
        ${gridSvg}
        <line x1="${padL}" y1="${yOf(minY).toFixed(1)}" x2="${W - padR}" y2="${yOf(minY).toFixed(1)}" stroke="var(--border-strong)" stroke-width="1.5"/>
        ${barsSvg}
      </svg>
    `;
  }

  // Exp 1 Interactive Chart (all 8 regimes)
  renderGroupedBarChart("chart-exp1", {
    ariaLabel: "Experiment 1 Dual-Domain Person IoU across 8 training regimes",
    categories: ["ZS COCO", "Synth-Only", "Real 20", "Mixed 20", "Real 50", "Mixed 50", "Real 100", "Mixed 100"],
    minY: 0.6,
    maxY: 0.92,
    ticks: [0.60, 0.70, 0.80, 0.90],
    series: [
      { name: "Real CORE4D PIoU", color: "#2563eb", values: [0.8359, 0.8240, 0.8657, 0.8671, 0.8800, 0.8780, 0.8852, 0.8783] },
      { name: "Unseen OOD PIoU", color: "#10b981", values: [0.8671, 0.8561, 0.7023, 0.8795, 0.7450, 0.8650, 0.7738, 0.8743] },
      { name: "Dual-Domain Mean", color: "#8b5cf6", values: [0.8515, 0.8401, 0.7840, 0.8733, 0.8125, 0.8715, 0.8295, 0.8763] }
    ]
  });

  // Exp 2 Interactive Chart (Metric Depth AbsRel across all 6 splits)
  renderGroupedBarChart("chart-exp2", {
    ariaLabel: "Experiment 2A Metric Depth AbsRel across 6 evaluation splits",
    categories: ["In-Domain EXO", "Cross-Scene bm08", "Overcast bm07", "Sunset bm04", "Night bm05", "EGO-POV"],
    minY: 0,
    maxY: 1.45,
    ticks: [0.0, 0.35, 0.70, 1.05, 1.40],
    series: [
      { name: "Depth-Only AbsRel", color: "#e07a5f", values: [0.194, 0.770, 0.260, 0.955, 0.438, 1.245] },
      { name: "Depth+Normal AbsRel", color: "#eab308", values: [0.249, 0.882, 0.288, 1.096, 0.463, 1.362] },
      { name: "Multi-Task (D+N+Mask)", color: "#10b981", values: [0.270, 0.821, 0.266, 1.036, 0.457, 1.340] }
    ]
  });

  // Exp 3 Interactive Chart (9 camera configurations)
  renderGroupedBarChart("chart-exp3", {
    ariaLabel: "Experiment 3 Multi-View 3D MPJPE, Coverage and Occlusion Recovery",
    categories: ["1 EXO", "2 EXO", "2+EGO", "4 EXO", "4+EGO", "6 EXO", "6+EGO", "8 EXO", "8+EGO"],
    minY: 0,
    maxY: 105,
    ticks: [0, 25, 50, 75, 100],
    series: [
      { name: "3D MPJPE (mm)", color: "#ef4444", values: [67.4, 12.6, 19.5, 9.7, 15.9, 9.1, 8.6, 6.4, 6.8] },
      { name: "Joint Coverage (%)", color: "#10b981", values: [55.4, 43.0, 51.4, 64.3, 62.0, 69.7, 66.8, 95.4, 100.0] },
      { name: "Occlusion Recovery (%)", color: "#f59e0b", values: [0.0, 0.0, 19.8, 27.8, 29.9, 37.9, 34.7, 79.2, 100.0] }
    ]
  });

  // Exp 4 Interactive Chart (SAM3 FT-1219 Zero-Shot Diagnostic Breakdown)
  (function renderExp4Diagnostic() {
    const host = document.getElementById("chart-exp4");
    if (!host) return;
    const rows = [
      { label: "Absent-Hand Specificity (15/15 TN)", val: 1.000, text: "100.0% (0% FP)", color: "#10b981" },
      { label: "Close-Up Hand Precision", val: 0.9790, text: "0.9790", color: "#10b981" },
      { label: "Close-Up Hand Dice / F1", val: 0.9413, text: "0.9413", color: "#10b981" },
      { label: "Close-Up Single-Actor IoU", val: 0.8891, text: "0.8891", color: "#10b981" },
      { label: "Best-Actor Overall IoU (129f)", val: 0.5010, text: "0.5010", color: "#2563eb" },
      { label: "Right-Hand Overall IoU", val: 0.5004, text: "0.5004", color: "#2563eb" },
      { label: "All-Hands Overall IoU (129f)", val: 0.3810, text: "0.3810", color: "#2563eb" },
      { label: "Left-Hand Overall IoU (-22.1 pp gap)", val: 0.2799, text: "0.2799", color: "#f43f5e" },
      { label: "Multi-Person Crowd 2-Slot IoU", val: 0.1170, text: "0.1170", color: "#f43f5e" }
    ];
    const W = 980, rowH = 30, padL = 268, padR = 128, padT = 10;
    const H = padT + rows.length * rowH + 10;
    const barMaxW = W - padL - padR;
    let body = "";
    rows.forEach((r, i) => {
      const y = padT + i * rowH;
      const bw = Math.max(4, r.val * barMaxW);
      body += `
        <text x="${padL - 12}" y="${y + 18}" text-anchor="end" font-size="12" font-weight="600" fill="var(--text-secondary)">${r.label}</text>
        <rect x="${padL}" y="${y + 6}" width="${barMaxW}" height="16" rx="4" fill="var(--bg-muted)"/>
        <rect class="chart-bar" x="${padL}" y="${y + 6}" width="${bw.toFixed(1)}" height="16" rx="4" fill="${r.color}">
          <title>${r.label}: ${r.text}</title>
        </rect>
        <text x="${(padL + bw + 8).toFixed(1)}" y="${y + 18}" font-size="11.5" font-weight="700" fill="var(--text)" class="mono">${r.text}</text>
      `;
    });
    host.innerHTML = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Experiment 4 SAM3 zero-shot hand segmentation diagnostic breakdown">${body}</svg>`;
  })();

  // Exp 5 Interactive Chart (Controlled 2x2 Causal Ablation across 5 groups x 4 headline metrics)
  (function renderExp5FactorialChart() {
    const host = document.getElementById("chart-exp5");
    if (!host) return;

    const groups = [
      { key: "A", short: "A", name: "Group A: Coarse OBB + Raw IK", color: "#f43f5e", mae: "7.06 mm" },
      { key: "B", short: "B", name: "Group B: Watertight Mesh + Raw IK", color: "#f59e0b", mae: "11.30 mm" },
      { key: "C", short: "C", name: "Group C: Coarse OBB + Stage-C SDF", color: "#0ea5e9", mae: "1.54 mm" },
      { key: "D", short: "D*", name: "Group D (Ours): Watertight Mesh + Stage-C SDF", color: "#10b981", mae: "0.56 mm", ours: true },
      { key: "D1", short: "D-1", name: "Control D-Single: Mesh + Stage-C (1 Obj, No CF-CAD)", color: "#8b5cf6", mae: "0.51 mm" }
    ];

    const panels = [
      {
        title: "3D Contact AUPRC (\u2191)",
        subtitle: "2.99\u00d7 vs A \u00b7 +20.6% vs D-1",
        maxY: 0.60,
        ticks: [0.0, 0.2, 0.4, 0.6],
        values: [0.1659, 0.2329, 0.2430, 0.4964, 0.4116],
        fmt: (v) => (v + 1e-9).toFixed(3),
        unit: ""
      },
      {
        title: "3D Contact F1@0.5 (\u2191)",
        subtitle: "+0.3083 interaction synergy",
        maxY: 0.60,
        ticks: [0.0, 0.2, 0.4, 0.6],
        values: [0.2895, 0.1910, 0.2811, 0.4909, 0.4513],
        fmt: (v) => (v + 1e-9).toFixed(3),
        unit: ""
      },
      {
        title: "2D Contact IoU (\u2191)",
        subtitle: "2.85\u00d7 vs Mesh+Raw IK",
        maxY: 0.42,
        ticks: [0.0, 0.14, 0.28, 0.42],
        values: [0.1891, 0.1135, 0.1971, 0.3234, 0.2627],
        fmt: (v) => (v + 1e-9).toFixed(3),
        unit: ""
      },
      {
        title: "FCR-Pen Penetration FP (% \u2193)",
        subtitle: "\u221291.1 pp vs Coarse OBB",
        maxY: 118,
        ticks: [0, 50, 100],
        values: [100.0, 28.88, 100.0, 8.86, 9.45],
        fmt: (v) => (v >= 99.9 ? "100%" : (v < 10 ? `${v.toFixed(2)}%` : `${v.toFixed(1)}%`)),
        unit: "%"
      }
    ];

    const W = 1040;
    const H = 290;
    const gapX = 16;
    const panelW = (W - gapX * 3) / 4;
    const padT = 56;
    const padB = 44;
    const padL = 14;
    const padR = 14;
    const plotH = H - padT - padB;
    const plotW = panelW - padL - padR;

    let svgBody = "";
    panels.forEach((p, pi) => {
      const ox = pi * (panelW + gapX);
      const baseY = padT + plotH;

      svgBody += `<rect x="${ox.toFixed(1)}" y="4" width="${panelW.toFixed(1)}" height="${H - 8}" rx="10" fill="var(--bg-elev)" stroke="var(--border)" stroke-width="1"/>`;
      svgBody += `<text x="${(ox + panelW / 2).toFixed(1)}" y="24" text-anchor="middle" font-size="12" font-weight="750" fill="var(--text)">${p.title}</text>`;
      svgBody += `<text x="${(ox + panelW / 2).toFixed(1)}" y="40" text-anchor="middle" font-size="10.2" font-weight="600" fill="var(--text-muted)">${p.subtitle}</text>`;

      p.ticks.forEach((t) => {
        const ty = (baseY - (t / p.maxY) * plotH).toFixed(1);
        svgBody += `<line x1="${(ox + padL).toFixed(1)}" y1="${ty}" x2="${(ox + panelW - padR).toFixed(1)}" y2="${ty}" stroke="${t === 0 ? "var(--border-strong)" : "var(--border)"}" stroke-dasharray="${t === 0 ? "none" : "3 3"}" stroke-width="${t === 0 ? "1.3" : "1"}"/>`;
      });

      const slotW = plotW / groups.length;
      const barW = Math.min(30, slotW - 10);

      groups.forEach((g, gi) => {
        const val = p.values[gi];
        const bx = ox + padL + gi * slotW + (slotW - barW) / 2;
        const bh = Math.max(4, (val / p.maxY) * (plotH - 12));
        const by = baseY - bh;
        const valText = p.fmt(val);
        const cx = (bx + barW / 2).toFixed(1);

        svgBody += `
          <rect class="chart-bar" x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="${g.color}" ${g.ours ? 'stroke="var(--text)" stroke-width="1.3"' : ""}>
            <title>${p.title} | ${g.name}: ${valText} (Tip Gap MAE: ${g.mae})</title>
          </rect>
          <text x="${cx}" y="${(by - 5).toFixed(1)}" text-anchor="middle" font-size="9.8" font-weight="${g.ours ? "800" : "700"}" fill="${g.ours ? "#10b981" : "var(--text-secondary)"}" class="mono">${valText}</text>
          <text x="${cx}" y="${(baseY + 18).toFixed(1)}" text-anchor="middle" font-size="10.8" font-weight="${g.ours ? "800" : "650"}" fill="${g.ours ? "#10b981" : "var(--text-secondary)"}">${g.short}</text>
        `;
      });
    });

    host.innerHTML = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Experiment 5 controlled 2x2 causal ablation comparing Groups A, B, C, D (Ours), and D-Single across 3D AUPRC, 3D F1, 2D IoU, and FCR-Pen">${svgBody}</svg>`;
  })();

  /* ------------------------------------------------------------------------
     8. Quickstart Code Tabs & Copy Buttons (Code + BibTeX)
     ------------------------------------------------------------------------ */
  const CODE_FILENAMES = {
    hf: "quickstart_hf.py",
    video: "render_8panel_video.sh",
    bench: "run_benchmarks.sh"
  };
  let activeCodeKey = "hf";
  const codeFilenameEl = document.getElementById("codeFilename");
  const copyCodeBtn = document.getElementById("copyCodeBtn");
  const copyBibBtn = document.getElementById("copyBibBtn");

  document.querySelectorAll(".code-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      activeCodeKey = tab.dataset.code;
      document.querySelectorAll(".code-tab").forEach((t) => t.classList.toggle("active", t === tab));
      document.querySelectorAll(".code-pane").forEach((p) => p.classList.toggle("active", p.id === `code-${activeCodeKey}`));
      if (codeFilenameEl) codeFilenameEl.textContent = CODE_FILENAMES[activeCodeKey] || "snippet.sh";
    });
  });

  if (copyCodeBtn) {
    copyCodeBtn.addEventListener("click", () => {
      const pane = document.getElementById(`code-${activeCodeKey}`);
      if (pane) copyText(pane.textContent.trim(), copyCodeBtn, "Copy");
    });
  }

  if (copyBibBtn) {
    copyBibBtn.addEventListener("click", () => {
      const bib = document.getElementById("bibtexText");
      if (bib) copyText(bib.textContent.trim(), copyBibBtn, "Copy BibTeX");
    });
  }

  /* ------------------------------------------------------------------------
     9. Full-Screen Click-to-Zoom Lightbox with Keyboard Navigation
     ------------------------------------------------------------------------ */
  const lightbox = document.getElementById("lightbox");
  const lbImg = document.getElementById("lbImg");
  const lbTitle = document.getElementById("lbTitle");
  const lbDesc = document.getElementById("lbDesc");
  const lbClose = document.getElementById("lbClose");
  const lbPrev = document.getElementById("lbPrev");
  const lbNext = document.getElementById("lbNext");

  let lbItems = [];
  let lbIndex = 0;

  function collectVisibleTriggers() {
    return Array.from(document.querySelectorAll(".lightbox-trigger")).filter((el) => {
      return el.offsetParent !== null; // only visible triggers (respects active tabs/filters!)
    });
  }

  function showLightboxAt(index) {
    if (!lbItems.length) return;
    lbIndex = (index + lbItems.length) % lbItems.length;
    const el = lbItems[lbIndex];
    const img = el.querySelector("img");
    if (!img) return;
    lbImg.src = img.getAttribute("src");
    lbImg.alt = img.getAttribute("alt") || "";
    lbTitle.textContent = el.dataset.title || img.alt || "";
    lbDesc.textContent = el.dataset.caption || "";
    lightbox.classList.add("open");
    document.body.style.overflow = "hidden";
  }

  function closeLightbox() {
    lightbox.classList.remove("open");
    document.body.style.overflow = "";
  }

  document.addEventListener("click", (ev) => {
    const trigger = ev.target.closest(".lightbox-trigger");
    if (!trigger) return;
    lbItems = collectVisibleTriggers();
    const idx = lbItems.indexOf(trigger);
    if (idx !== -1) showLightboxAt(idx);
  });

  if (lbClose) lbClose.addEventListener("click", closeLightbox);
  if (lbPrev) lbPrev.addEventListener("click", () => showLightboxAt(lbIndex - 1));
  if (lbNext) lbNext.addEventListener("click", () => showLightboxAt(lbIndex + 1));

  if (lightbox) {
    lightbox.addEventListener("click", (ev) => {
      if (ev.target === lightbox) closeLightbox();
    });
  }

  document.addEventListener("keydown", (ev) => {
    if (!lightbox || !lightbox.classList.contains("open")) return;
    if (ev.key === "Escape") closeLightbox();
    else if (ev.key === "ArrowLeft") showLightboxAt(lbIndex - 1);
    else if (ev.key === "ArrowRight") showLightboxAt(lbIndex + 1);
  });

  /* ------------------------------------------------------------------------
     10. Subtle Active Section Nav Highlight on Scroll
     ------------------------------------------------------------------------ */
  const navLinks = Array.from(document.querySelectorAll(".nav-links a"));
  const sections = navLinks
    .map((a) => document.querySelector(a.getAttribute("href")))
    .filter(Boolean);

  if ("IntersectionObserver" in window && sections.length) {
    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const id = "#" + entry.target.id;
            navLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === id));
          }
        });
      },
      { rootMargin: "-25% 0px -65% 0px" }
    );
    sections.forEach((sec) => obs.observe(sec));
  }
})();
