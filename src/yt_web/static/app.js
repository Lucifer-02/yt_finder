"use strict";

(() => {
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const terminalStatuses = new Set(["completed", "partial", "failed", "cancelled", "interrupted"]);
  const statuses = { queued: "Đang chờ", running: "Đang xử lý", completed: "Hoàn tất", partial: "Hoàn tất một phần", failed: "Có lỗi", cancelled: "Đã hủy", interrupted: "Bị gián đoạn" };
  const modes = { manual: "Phụ đề thủ công", auto_generated: "Phụ đề tự động", translated: "Bản dịch tự động", unknown: "Không rõ loại phụ đề", whisper: "Whisper" };
  const state = { view: "search", jobs: new Map(), selectedJob: null, events: new Map(), jobsTimer: null, jobsLoading: false, jobsReloadRequested: false, detailLoading: new Set(), page: 1, limit: 20, libraryGeneration: 0, toastTimer: null };
  const filterMetadata = { channels: [], languages: [], source_modes: [] };
  const filterRoot = { join: "AND", negate: false, children: [{ field: "language", operator: "family", values: ["vi"] }] };
  const filterFields = {
    language: { label: "Ngôn ngữ", type: "choice" },
    channel_id: { label: "Kênh", type: "choice" },
    source: { label: "Nguồn transcript", type: "choice" },
    source_mode: { label: "Loại phụ đề / engine", type: "choice" },
    title: { label: "Tiêu đề video", type: "text" },
    description: { label: "Mô tả video", type: "text" },
    video_id: { label: "ID video", type: "text" },
    channel_title: { label: "Tên kênh", type: "text" },
    channel_url: { label: "URL kênh", type: "text" },
    updated_at: { label: "Ngày cập nhật transcript (UTC)", type: "date" },
  };
  const filterOperators = {
    family: "là (cả biến thể)", eq: "là", ne: "khác", in: "thuộc một trong", not_in: "không thuộc các giá trị",
    contains: "chứa", not_contains: "không chứa", starts: "bắt đầu bằng", ends: "kết thúc bằng",
    on: "vào ngày", before: "trước ngày", after: "sau ngày", between: "trong khoảng", not_between: "ngoài khoảng",
    empty: "chưa có giá trị", not_empty: "đã có giá trị",
  };
  const number = value => new Intl.NumberFormat("vi-VN").format(Number(value) || 0);
  const clock = value => { const seconds = Math.max(0, Math.floor(Number(value) || 0)); const hours = Math.floor(seconds / 3600); return hours ? `${hours}:${String(Math.floor(seconds / 60) % 60).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}` : `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`; };
  const date = value => { if (!value) return ""; const parsed = new Date(value); return Number.isNaN(parsed.valueOf()) ? "" : parsed.toLocaleString("vi-VN", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" }); };
  const briefTime = value => { const parsed = new Date(value); return Number.isNaN(parsed.valueOf()) ? "" : parsed.toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit", second: "2-digit" }); };

  function el(tag, className, content) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (content !== undefined && content !== null) node.textContent = String(content);
    return node;
  }

  function link(text, href, className = "") {
    const node = el("a", className, text);
    node.href = href;
    node.target = "_blank";
    node.rel = "noopener noreferrer";
    return node;
  }

  function videoURL(videoId, start) {
    const url = new URL("https://www.youtube.com/watch");
    url.searchParams.set("v", String(videoId || ""));
    if (Number.isFinite(Number(start)) && Number(start) > 0) url.searchParams.set("t", `${Math.floor(Number(start))}s`);
    return url.href;
  }

  function notice(selector, message) {
    const node = $(selector);
    node.textContent = message || "";
    node.classList.toggle("hidden", !message);
  }

  function toast(message, error = false) {
    const node = $("#toast");
    clearTimeout(state.toastTimer);
    node.textContent = message;
    node.classList.toggle("error", error);
    node.classList.remove("hidden");
    state.toastTimer = setTimeout(() => node.classList.add("hidden"), 5000);
  }

  function errorMessage(body, fallback) {
    if (typeof body?.detail === "string") return body.detail;
    if (Array.isArray(body?.detail)) return body.detail.map(item => `${(item.loc || []).filter(part => part !== "body").join(".")}: ${item.msg || "Giá trị không hợp lệ"}`).join("; ");
    if (typeof body?.error === "string") return body.error;
    return fallback;
  }

  async function api(path, options = {}) {
    const headers = { Accept: "application/json", ...options.headers };
    if (options.body !== undefined) headers["Content-Type"] = "application/json";
    if (options.method && options.method !== "GET") headers["X-YT-Request"] = "1";
    let response;
    try { response = await fetch(path, { ...options, headers, credentials: "same-origin", cache: "no-store" }); }
    catch (error) { if (error.name === "AbortError") throw error; throw new Error("Không kết nối được với ứng dụng. Kiểm tra web server rồi thử lại."); }
    const body = await response.json().catch(() => null);
    if (!response.ok) throw new Error(errorMessage(body, `Yêu cầu chưa thực hiện được (${response.status}).`));
    return body;
  }

  function emptyState(title, description, action) {
    const node = el("div", "state");
    node.append(el("h3", "", title), el("p", "", description));
    if (action) { const anchor = el("a", "button secondary", action.label); anchor.href = action.href; node.append(anchor); }
    return node;
  }

  function loadingState(title, description) {
    const node = el("div", "loading-state");
    node.setAttribute("role", "status");
    node.append(el("span", "spinner"), el("strong", "", title));
    if (description) node.append(el("p", "", description));
    return node;
  }

  function setView() {
    const name = location.hash.slice(1);
    if (name === "main") return;
    const view = ["search", "collections", "library"].includes(name) ? name : "search";
    state.view = view;
    $$(".view").forEach(node => node.classList.toggle("hidden", node.id !== `view-${view}`));
    $$(".nav-link").forEach(node => { const active = node.dataset.view === view; node.classList.toggle("active", active); if (active) node.setAttribute("aria-current", "page"); else node.removeAttribute("aria-current"); });
    const title = { search: "Tìm kiếm", collections: "Thu thập", library: "Thư viện" }[view];
    document.title = `${title} · YT Finder`;
    if (view === "collections") loadJobs();
    if (view === "library") { loadLibraryMetadata(); loadVideos(); }
    if ($("#processing-logs")?.open && $("#log-selected-job")?.checked) syncLogStream();
  }

  async function health() {
    try {
      const data = await api("/api/health");
      const ready = data.status === "ok";
      $("#connection-dot").className = `connection-dot ${ready ? "ready" : "offline"}`;
      $("#connection-label").textContent = ready ? "Đã kết nối" : "Cần kiểm tra kết nối";
      const missing = [];
      if (data.components?.collector === false) missing.push("thu thập");
      if (data.components?.search === false) missing.push("tìm kiếm");
      notice("#global-notice", missing.length ? `Chức năng ${missing.join(" và ")} chưa sẵn sàng. Hãy chuẩn bị môi trường theo hướng dẫn khởi chạy.` : "");
    } catch (error) {
      $("#connection-dot").className = "connection-dot offline";
      $("#connection-label").textContent = "Mất kết nối";
      notice("#global-notice", error.message);
    }
  }

  function updateChannelSelect(selector, channels) {
    const select = $(selector);
    const previous = select.value;
    select.replaceChildren(el("option", "", "Tất cả kênh"));
    select.options[0].value = "";
    for (const channel of channels) { const option = el("option", "", channel.title || channel.id); option.value = channel.id; select.append(option); }
    if ([...select.options].some(option => option.value === previous)) select.value = previous;
  }

  async function loadLibraryMetadata() {
    try {
      const data = await api("/api/library");
      $$("[data-stat]").forEach(node => { node.textContent = number(data.stats?.[node.dataset.stat]); });
      const metadataChanged = JSON.stringify(filterMetadata) !== JSON.stringify({ channels: data.channels || [], languages: data.languages || [], source_modes: data.source_modes || [] });
      Object.assign(filterMetadata, { channels: data.channels || [], languages: data.languages || [], source_modes: data.source_modes || [] });
      if (metadataChanged) renderFilterBuilder();
      updateChannelSelect("#library-channel", data.channels || []);
      $("#library-updated").textContent = data.stats?.last_updated ? `Cập nhật gần nhất: ${date(data.stats.last_updated)}` : (data.has_database ? "Thư viện chưa có transcript" : "Thu thập video để bắt đầu xây thư viện");
    } catch (error) {
      $("#library-updated").textContent = "Chưa đọc được thư viện";
      if (state.view === "library") notice("#library-error", error.message);
    }
  }

  function updateSearchMode() {
    const mode = $("#search-mode").value;
    const usesDense = mode === "hybrid" || mode === "semantic";
    const hybrid = mode === "hybrid";
    for (const id of ["search-model", "search-device", "search-batch-size", "search-min-similarity", "search-offline"]) {
      const field = $("#" + id);
      field.disabled = !usesDense;
      field.closest(".field, .check-field")?.classList.toggle("hidden", !usesDense);
    }
    const rerankField = $("#search-rerank");
    rerankField.disabled = !hybrid;
    rerankField.closest(".check-field")?.classList.toggle("hidden", !hybrid);
    $('[data-mode-group="dense"]').classList.toggle("hidden", !usesDense);
    $('[data-mode-group="hybrid"]').classList.toggle("hidden", !hybrid);
    const usesRerank = hybrid && rerankField.checked;
    for (const id of ["search-reranker", "search-rerank-top", "search-min-rerank-score"]) {
      const field = $("#" + id);
      field.disabled = !usesRerank;
      field.closest(".field")?.classList.toggle("hidden", !usesRerank);
    }
    const notes = {
      hybrid: "Kết hợp tìm theo từ khóa (BM25) và ngữ nghĩa (vector), rồi mặc định xếp hạng lại các kết quả đầu bằng Cross-Encoder.",
      semantic: "Chỉ tìm theo ngữ nghĩa (vector): lấy các đoạn có ý nghĩa gần với nội dung nhập, xếp theo độ tương đồng cosine.",
      keyword: 'Tìm đủ các từ trong transcript hoặc tiêu đề (BM25), ưu tiên khớp đúng dấu và hỗ trợ không dấu. Dùng "cụm từ" để khớp đúng thứ tự từ; dấu câu như + không được phân biệt.',
      exact: "Khớp nguyên văn chuỗi con (giữ dấu tiếng Việt và dấu câu như C++, NAD+), không phân biệt chữ hoa/thường.",
    };
    $("#search-mode-note").textContent = notes[mode] || "";
  }
  $("#search-mode").addEventListener("change", updateSearchMode);
  $("#search-rerank").addEventListener("change", updateSearchMode);
  updateSearchMode();

  function operatorsFor(field) {
    if (filterFields[field].type === "date") return ["on", "before", "after", "between", "not_between", "empty", "not_empty"];
    if (filterFields[field].type === "choice") return [...(field === "language" ? ["family"] : []), "eq", "ne", "in", "not_in", "empty", "not_empty"];
    return ["eq", "ne", "contains", "not_contains", "starts", "ends", "empty", "not_empty"];
  }

  function choicesFor(rule) {
    let choices;
    if (rule.field === "channel_id") choices = filterMetadata.channels.map(channel => [channel.id, filterMetadata.channels.filter(other => other.title === channel.title).length > 1 ? `${channel.title} (${channel.id})` : (channel.title || channel.id)]);
    else if (rule.field === "language") choices = [...new Set(["vi", ...filterMetadata.languages])].sort().map(value => [value, value]);
    else if (rule.field === "source") choices = [["youtube", "Phụ đề YouTube"], ["generate", "Tạo từ audio"]];
    else choices = filterMetadata.source_modes.map(value => [value, modes[value] || value]);
    for (const value of rule.values) if (value && !choices.some(([key]) => key === value)) choices.push([value, value]);
    return choices;
  }

  function newFilterRule() { return { field: "title", operator: "contains", values: [""] }; }

  function filterSelect(className, label, choices, value, changed) {
    const select = el("select", className);
    select.setAttribute("aria-label", label);
    for (const [key, title] of choices) { const option = el("option", "", title); option.value = key; select.append(option); }
    select.value = value;
    select.addEventListener("change", () => changed(select.value));
    return select;
  }

  function filterButton(text, action, clicked, label) {
    const button = el("button", "button secondary small", text);
    button.type = "button";
    button.dataset.action = action;
    if (label) button.setAttribute("aria-label", label);
    button.addEventListener("click", clicked);
    return button;
  }

  function renderFilterRule(rule, parent) {
    const row = el("div", "filter-rule");
    row.dataset.field = rule.field;
    row.append(filterSelect("filter-field", "Thuộc tính", Object.entries(filterFields).map(([key, field]) => [key, field.label]), rule.field, field => {
      rule.field = field; rule.operator = operatorsFor(field)[0]; rule.values = [""]; renderFilterBuilder();
    }));
    row.append(filterSelect("filter-operator", "Phép so sánh", operatorsFor(rule.field).map(key => [key, filterOperators[key]]), rule.operator, operator => {
      rule.operator = operator;
      rule.values = ["in", "not_in"].includes(operator) ? rule.values.filter(Boolean) : ["between", "not_between"].includes(operator) ? [rule.values[0] || "", rule.values[1] || ""] : [rule.values[0] || ""];
      renderFilterBuilder();
    }));
    const values = el("div", "filter-values");
    if (!["empty", "not_empty"].includes(rule.operator)) {
      const multiple = ["in", "not_in"].includes(rule.operator);
      if (filterFields[rule.field].type === "choice") {
        if (multiple) {
          values.classList.add("filter-choices");
          for (const [value, title] of choicesFor(rule)) {
            const label = el("label", "filter-choice"); const input = el("input"); input.type = "checkbox"; input.value = value; input.checked = rule.values.includes(value);
            input.addEventListener("change", () => { rule.values = [...$$('input:checked', values)].map(item => item.value); });
            label.append(input, el("span", "", title)); values.append(label);
          }
          if (!values.children.length) values.append(el("span", "field-note", "Thư viện chưa có giá trị để chọn."));
        } else {
          const select = filterSelect("filter-value", "Giá trị", [["", "Chọn giá trị"], ...choicesFor(rule)], rule.values[0] || "", value => { rule.values = [value]; });
          select.required = true; values.append(select);
        }
      } else {
        const count = ["between", "not_between"].includes(rule.operator) ? 2 : 1;
        for (let index = 0; index < count; index += 1) {
          const input = el("input", "filter-value"); input.type = filterFields[rule.field].type === "date" ? "date" : "text"; input.required = true; input.value = rule.values[index] || "";
          input.setAttribute("aria-label", count === 2 ? (index ? "Đến ngày" : "Từ ngày") : "Giá trị");
          input.placeholder = "Nhập giá trị"; input.addEventListener("input", () => { rule.values[index] = input.value; }); values.append(input);
        }
      }
    }
    row.append(values, filterButton("Xóa", "remove-rule", () => { parent.children.splice(parent.children.indexOf(rule), 1); renderFilterBuilder(); }, "Xóa điều kiện"));
    return row;
  }

  function renderFilterGroup(group, parent = null) {
    const box = el("div", "filter-group");
    const header = el("div", "filter-group-header");
    const join = filterSelect("filter-join", "Ghép điều kiện", [["AND", "Tất cả điều kiện"], ["OR", "Bất kỳ điều kiện nào"]], group.join, value => { group.join = value; });
    const label = el("label", "filter-choice"); const negate = el("input", "filter-negate"); negate.type = "checkbox"; negate.checked = group.negate;
    negate.disabled = !group.children.length; if (negate.disabled) { group.negate = false; negate.checked = false; }
    negate.addEventListener("change", () => { group.negate = negate.checked; }); label.append(negate, el("span", "", "Loại trừ nhóm"));
    header.append(el("span", "filter-lead", "Video thỏa"), join, label); if (parent) header.append(filterButton("Xóa nhóm", "remove-group", () => { parent.children.splice(parent.children.indexOf(group), 1); renderFilterBuilder(); }));
    const children = el("div", "filter-children");
    for (const child of group.children) children.append(child.children ? renderFilterGroup(child, group) : renderFilterRule(child, group));
    if (!group.children.length) children.append(el("p", "field-note", parent ? "Thêm điều kiện vào nhóm này hoặc xóa nhóm." : "Đang chọn mọi video, ngôn ngữ và nguồn transcript."));
    const actions = el("div", "filter-actions");
    actions.append(filterButton("Thêm điều kiện", "add-rule", () => { group.children.push(newFilterRule()); renderFilterBuilder(); }), filterButton("Thêm nhóm", "add-group", () => { group.children.push({ join: "AND", negate: false, children: [newFilterRule()] }); renderFilterBuilder(); }));
    box.append(header, children, actions);
    return box;
  }

  function renderFilterBuilder() {
    $("#search-filter-builder").replaceChildren(renderFilterGroup(filterRoot));
    notice("#search-filter-error", "");
  }

  function literal(value) { return "'" + String(value).replaceAll("'", "''") + "'"; }
  function escapedPattern(value) { return String(value).replace(/[!%_]/g, character => "!" + character); }
  function nextDay(value) { const day = new Date(value + "T00:00:00Z"); day.setUTCDate(day.getUTCDate() + 1); return day.toISOString().slice(0, 10); }

  function compileFilterRule(rule) {
    const field = rule.field; const operator = rule.operator; const values = rule.values;
    if (operator === "empty") return `(${field} IS NULL OR ${field} = '')`;
    if (operator === "not_empty") return `(${field} IS NOT NULL AND ${field} != '')`;
    if (!values.length || values.some(value => !String(value).trim())) throw new Error("Hãy chọn hoặc nhập đủ giá trị cho mỗi điều kiện.");
    const value = values[0];
    if (operator === "family") return `(${field} LIKE ${literal(escapedPattern(value))} ESCAPE '!' OR ${field} LIKE ${literal(escapedPattern(value) + "-%")} ESCAPE '!')`;
    if (["in", "not_in"].includes(operator)) return `${field} ${operator === "in" ? "IN" : "NOT IN"} (${values.map(literal).join(", ")})`;
    if (filterFields[field].type === "date") {
      if (["between", "not_between"].includes(operator)) {
        if (!values[1] || value > values[1]) throw new Error("Ngày bắt đầu phải trước hoặc bằng ngày kết thúc.");
        const interval = `(${field} >= ${literal(value)} AND ${field} < ${literal(nextDay(values[1]))})`;
        return operator === "between" ? interval : `NOT ${interval}`;
      }
      if (operator === "on") return `(${field} >= ${literal(value)} AND ${field} < ${literal(nextDay(value))})`;
      return `${field} ${operator === "before" ? "<" : ">="} ${literal(operator === "before" ? value : nextDay(value))}`;
    }
    if (["contains", "not_contains", "starts", "ends"].includes(operator)) {
      const pattern = (operator === "starts" ? "" : "%") + escapedPattern(value) + (operator === "ends" ? "" : "%");
      return `${field} ${operator === "not_contains" ? "NOT LIKE" : "LIKE"} ${literal(pattern)} ESCAPE '!'`;
    }
    return `${field} ${operator === "eq" ? "=" : "!="} ${literal(value)}`;
  }

  function compileFilterGroup(group, root = false) {
    if (!group.children.length) { if (root) return "1 = 1"; throw new Error("Nhóm điều kiện còn trống. Thêm điều kiện hoặc xóa nhóm trước khi tìm."); }
    const expression = "(" + group.children.map(child => child.children ? compileFilterGroup(child) : compileFilterRule(child)).join(` ${group.join} `) + ")";
    return group.negate ? `NOT ${expression}` : expression;
  }
  renderFilterBuilder();
  $("#search-form").addEventListener("invalid", event => {
    if (event.target.closest("#search-filter-builder")) notice("#search-filter-error", "Hãy chọn hoặc nhập đủ giá trị cho mỗi điều kiện.");
  }, true);

  async function search(event) {
    event?.preventDefault();
    const form = $("#search-form");
    if (!form.reportValidity()) return;
    let where;
    try { where = compileFilterGroup(filterRoot, true); }
    catch (error) { notice("#search-filter-error", error.message); return; }
    notice("#search-filter-error", "");
    const query = $("#query").value.trim();
    if (!query) { $("#query").focus(); return; }
    const submit = $("#search-submit");
    if (submit.disabled) return;
    submit.disabled = true;
    submit.setAttribute("aria-busy", "true");
    $("#search-results").setAttribute("aria-busy", "true");
    submit.querySelector("span").textContent = "Đang tìm…";
    notice("#search-error", "");
    $("#search-welcome").classList.add("hidden");
    $("#results-heading").classList.add("hidden");
    const mode = $("#search-mode").value;
    const usesDense = mode === "hybrid" || mode === "semantic";
    $("#search-results").replaceChildren(loadingState("Đang tìm trong thư viện…", usesDense ? "Lần đầu có thể cần tải mô hình và chuẩn bị chỉ mục." : "Đang tìm trực tiếp trên transcript."));
    const usesRerank = mode === "hybrid" && $("#search-rerank").checked;
    const payload = {
      query, moments_per_video: Number($("#search-moments").value), mode, rerank: mode === "hybrid" ? $("#search-rerank").checked : null,
      reranker: usesRerank ? $("#search-reranker").value : "mmarco",
      rerank_top: usesRerank ? Number($("#search-rerank-top").value) : 40,
      min_rerank_score: usesRerank ? optionalNumber("#search-min-rerank-score") : null,
      window_seconds: Number($("#search-window-seconds").value),
      stride_seconds: Number($("#search-stride-seconds").value),
      top: Number($("#search-top").value),
      model: $("#search-model").value, device: $("#search-device").value || null,
      batch_size: Number($("#search-batch-size").value), offline: $("#search-offline").checked,
      min_similarity: usesDense ? optionalNumber("#search-min-similarity") : null, ...pathOptions("search", ["db", "search_db"]),
    };
    payload.where = where;
    try {
      const data = await api("/api/search", { method: "POST", body: JSON.stringify(payload) });
      renderResults(data, query);
    } catch (error) {
      $("#search-results").replaceChildren();
      notice("#search-error", error.message);
    } finally {
      submit.disabled = false;
      submit.removeAttribute("aria-busy");
      $("#search-results").setAttribute("aria-busy", "false");
      submit.querySelector("span").textContent = "Tìm kiếm";
    }
  }

  function renderResults(data, query) {
    const results = Array.isArray(data?.results) ? data.results : [];
    const container = $("#search-results");
    container.replaceChildren();
    $("#results-heading").classList.remove("hidden");
    $("#result-count").textContent = number(results.length);
    $("#results-download").classList.toggle("hidden", !results.length);
    state.lastResults = data;
    $("#results-summary").textContent = `“${query}”${Number.isFinite(data.elapsed_seconds) ? ` · ${data.elapsed_seconds.toLocaleString("vi-VN", { maximumFractionDigits: 2 })} giây` : ""}`;
    if (!results.length) {
      container.append(emptyState("Chưa tìm thấy nội dung phù hợp", "Thử cách diễn đạt khác, nới điều kiện chọn video hoặc thu thập thêm transcript.", { label: "Đến trang Thu thập", href: "#collections" }));
      return;
    }
    const expandButtons = [];
    results.forEach((item, index) => {
      const card = el("article", "result-card");
      card.append(el("div", "result-index", String(index + 1).padStart(2, "0")));
      const main = el("div", "result-main");
      const top = el("div", "result-top");
      const title = el("div");
      title.append(link(item.title || item.video_id, videoURL(item.video_id), "result-title"), el("div", "result-channel", item.channel_title || item.channel_id));
      top.append(title);
      const tags = el("div", "result-tags");
      tags.append(el("span", "tag", item.language || "—"), el("span", "tag", item.transcript_source === "generate" ? "Tạo từ audio" : "YouTube"), el("span", "tag", modes[item.source_mode] || item.source_mode || ""));
      main.append(top, tags);
      const moments = Array.isArray(item.moments) && item.moments.length ? item.moments : [item];
      moments.forEach((moment, momentIndex) => {
        const section = el("section", "result-moment");
        const jump = moment.match_start ?? moment.start;
        const refined = moment.match_start != null && moment.match_start > moment.start;
        const time = link(`Đoạn ${momentIndex + 1} · ▶ ${clock(moment.start)} – ${clock(moment.end)}${refined ? ` · mở từ ${clock(jump)}` : ""}`, videoURL(item.video_id, jump), "result-time");
        time.title = refined ? `Mở video tại ${clock(jump)} (đoạn khớp trong cửa sổ)` : "Mở video từ đầu đoạn kết quả";
        const transcript = el("p", "transcript clamped", moment.text || "");
        const bottom = el("div", "result-bottom");
        const expand = el("button", "button quiet small hidden", "Xem thêm");
        expand.type = "button";
        expand.setAttribute("aria-expanded", "false");
        expand.addEventListener("click", () => { const clamped = transcript.classList.toggle("clamped"); expand.textContent = clamped ? "Xem thêm" : "Thu gọn"; expand.setAttribute("aria-expanded", String(!clamped)); });
        expandButtons.push([transcript, expand]);
        bottom.append(expand);
        const metadata = el("details", "result-metadata");
        metadata.append(el("summary", "", "Thông số xếp hạng"));
        const values = { "Điểm": moment.score, "Độ tương đồng": moment.similarity, "Điểm xếp hạng lại": moment.rerank_score, "Khớp tại giây": moment.match_start, "Ngôn ngữ": item.language, "Loại phụ đề / engine": item.source_mode, "Cấu hình transcript": item.transcript_config };
        const description = el("dl", "metadata-list");
        for (const [key, value] of Object.entries(values)) if (value !== undefined && value !== null) description.append(el("dt", "", key), el("dd", "", value === "" ? "—" : value));
        metadata.append(description);
        section.append(time, transcript, bottom, metadata);
        main.append(section);
      });
      card.append(main);
      container.append(card);
    });
    // Read every layout value first, then write, to avoid a forced reflow per card.
    const overflowing = expandButtons.map(([transcript]) => transcript.scrollHeight > transcript.clientHeight + 1);
    expandButtons.forEach(([, expand], index) => expand.classList.toggle("hidden", !overflowing[index]));
  }

  function updateMode() {
    const generated = $("input[name=collection-mode]:checked").value === "generate";
    $("#direct-language-field").classList.toggle("hidden", generated);
    $("#generate-fields").classList.toggle("hidden", !generated);
    $("#collection-language").disabled = generated;
    $("#collection-language").required = !generated;
    $("#collection-engine").disabled = !generated;
    $("#collection-engine-model").disabled = !generated;
  }

  function collectionPayload() {
    const mode = $("input[name=collection-mode]:checked").value;
    return normalizeCollection({ target: $("#collection-target").value.trim(), mode, language: $("#collection-language").value.trim(), refresh: $("#collection-refresh").checked, engine: $("#collection-engine").value || "whisper", engine_model: $("#collection-engine-model").value || "medium", device: $("#collection-device").value || null, cookies: $("#collection-cookies").value.trim() || null, ...pathOptions("collection", ["db"]) });
  }

  function retryPayload(job) {
    const request = job.request || {};
    const mode = request.mode === "generate" ? "generate" : "direct";
    return normalizeCollection({ ...request, target: request.target || job.target, mode });
  }

  async function enqueue(payload) {
    const job = await api("/api/collections", { method: "POST", body: JSON.stringify(payload) });
    state.jobs.set(job.id, job);
    state.selectedJob = job.id;
    renderJobs();
    renderSelectedJob();
    await loadJobs();
    await loadJobEvents(job.id);
    toast("Đã thêm lượt thu thập vào danh sách.");
    return job;
  }

  async function submitCollection(event) {
    event.preventDefault();
    if (!$("#collection-form").reportValidity()) return;
    const button = $("#collection-submit");
    if (button.disabled) return;
    const payload = collectionPayload();
    if (!payload.target) { $("#collection-target").focus(); return; }
    button.disabled = true;
    notice("#collection-error", "");
    try { await enqueue(payload); }
    catch (error) { notice("#collection-error", error.message); }
    finally { button.disabled = false; }
  }

  function countSummary(counts = {}) {
    const node = el("div", "job-counts");
    for (const [key, label] of [["indexed", "đã lưu"], ["cached", "đã có sẵn"], ["unavailable", "không có phụ đề"], ["errors", "lỗi"]]) {
      if (!counts[key] && key !== "indexed" && key !== "cached") continue;
      const item = el("span");
      item.append(el("strong", "", number(counts[key])), document.createTextNode(` ${label}`));
      node.append(item);
    }
    return node;
  }

  function jobStatus(job) { return el("span", `status-badge ${job.status || "queued"}`, statuses[job.status] || job.status || "Đang chờ"); }

  function jobProgress(job) {
    const fragment = document.createDocumentFragment();
    const progress = job.progress || {};
    const counts = job.result?.counts || progress.counts || {};
    const total = Number(progress.total || counts.listed || 0);
    const position = Number(progress.position || 0);
    const done = ["indexed", "cached", "unavailable", "errors"].reduce((sum, key) => sum + (Number(counts[key]) || 0), 0);
    const current = progress.title || (job.status === "queued" ? "Sẵn sàng khi đến lượt" : job.status === "running" ? "Đang lấy thông tin video…" : statuses[job.status] || "");
    fragment.append(el("div", "job-current", `${total ? `${number(Math.min(position || done, total))}/${number(total)} · ` : ""}${current}`));
    const bar = el("progress", "job-progress");
    bar.max = 100;
    bar.setAttribute("aria-label", "Tiến độ thu thập");
    if (total) bar.value = Math.min(100, done / total * 100);
    else if (job.status !== "running") bar.value = job.status === "completed" ? 100 : 0;
    fragment.append(bar, countSummary(counts));
    return fragment;
  }

  function renderJobs() {
    const container = $("#job-list");
    const jobs = [...state.jobs.values()].sort((a, b) => String(b.created_at || "").localeCompare(String(a.created_at || "")));
    const active = jobs.filter(job => !terminalStatuses.has(job.status)).length;
    $("#active-job-count").textContent = number(active);
    $("#active-job-count").classList.toggle("hidden", active === 0);
    $("#jobs-description").textContent = jobs.length ? `${number(jobs.length)} lượt${active ? ` · ${number(active)} đang chờ hoặc xử lý` : ""}` : "Theo dõi tiến độ và kết quả xử lý";
    container.replaceChildren();
    if (!jobs.length) { container.append(emptyState("Chưa có lượt thu thập", "Nhập liên kết YouTube ở biểu mẫu để bắt đầu xây thư viện.")); return; }
    for (const job of jobs) {
      const card = el("article", `job-card${state.selectedJob === job.id ? " selected" : ""}`);
      const top = el("div", "job-card-top");
      const text = el("div");
      const title = el("div", "job-title", job.target || job.request?.target || "Lượt thu thập");
      title.title = title.textContent;
      const mode = job.request?.mode === "generate" ? `Tạo từ audio · Whisper${job.request?.engine_model ? ` ${job.request.engine_model}` : ""}` : `Phụ đề YouTube${job.request?.language ? ` · ${job.request.language}` : ""}`;
      text.append(title, el("div", "job-meta", `${mode} · ${date(job.created_at)}`));
      if (job.error && (job.status === "failed" || job.status === "interrupted")) text.append(el("div", "job-error", job.error));
      top.append(text, jobStatus(job));
      const actions = el("div", "job-actions");
      const selected = state.selectedJob === job.id;
      const details = el("button", "button quiet small", selected ? "Đang xem" : "Xem chi tiết");
      details.type = "button";
      if (selected) details.setAttribute("aria-pressed", "true");
      details.addEventListener("click", () => { state.selectedJob = job.id; renderJobs(); renderSelectedJob(); loadJobEvents(job.id); revealJobDetail(); });
      const operations = el("div");
      if (terminalStatuses.has(job.status)) {
        const retry = el("button", "button quiet small", "Chạy lại"); retry.type = "button";
        retry.addEventListener("click", async () => { retry.disabled = true; try { await enqueue(retryPayload(job)); } catch (error) { toast(error.message, true); } finally { retry.disabled = false; } });
        operations.append(retry);
      } else {
        const cancel = el("button", "button quiet small danger", "Hủy lượt"); cancel.type = "button";
        cancel.addEventListener("click", async () => { cancel.disabled = true; try { const updated = await api(`/api/collections/${encodeURIComponent(job.id)}/cancel`, { method: "POST" }); state.jobs.set(job.id, updated); renderJobs(); renderSelectedJob(); scheduleJobs(500); toast("Đã gửi yêu cầu hủy. Các transcript đã lưu được giữ lại."); } catch (error) { toast(error.message, true); cancel.disabled = false; } });
        operations.append(cancel);
      }
      actions.append(details, operations);
      card.append(top, jobProgress(job), actions);
      container.append(card);
    }
  }

  function revealJobDetail() {
    const panel = $("#job-detail");
    if (panel.classList.contains("hidden")) return;
    panel.scrollIntoView({ block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    panel.focus({ preventScroll: true });
  }

  function renderSelectedJob() {
    const job = state.jobs.get(state.selectedJob);
    $("#job-detail").classList.toggle("hidden", !job);
    if ($("#processing-logs").open && $("#log-selected-job").checked) syncLogStream();
    if (!job) return;
    const detail = $("#job-detail-content");
    detail.replaceChildren(el("p", "detail-target", job.target || job.request?.target || ""));
    if (job.error) detail.append(el("p", "detail-error", job.error));
    renderEvents(job.id);
  }

  function eventDescription(item) {
    const event = item.payload || {};
    if (event.message) return String(event.message);
    if (event.kind === "video_started" || item.kind === "video_started") return `${event.cached ? "Dùng transcript đã có" : "Đang xử lý"}: ${event.title || event.video_id || "video"}`;
    if (event.kind === "video_finished" || item.kind === "video_finished") { const counts = event.counts || {}; return `${counts.indexed ? "Đã lưu" : counts.cached ? "Đã có transcript" : counts.unavailable ? "Không có phụ đề phù hợp" : counts.errors ? "Xử lý lỗi" : "Đã xử lý"}: ${event.title || event.video_id || "video"}`; }
    if (event.kind === "summary" || item.kind === "summary") return "Đã tổng hợp kết quả lượt thu thập.";
    const phase = event.phase || event.kind || item.kind;
    if (phase) return `${phase}${event.model ? ` · ${event.model}` : ""}${event.total ? ` · ${event.completed || 0}/${event.total}` : ""}`;
    return "Đã cập nhật trạng thái xử lý.";
  }

  function renderEvents(jobId) {
    if (state.selectedJob !== jobId) return;
    const container = $("#job-events");
    const events = state.events.get(jobId)?.items || [];
    container.replaceChildren();
    if (!events.length) { container.append(el("li", "", "Chưa có diễn biến xử lý.")); return; }
    for (const item of events) {
      const row = el("li");
      const time = el("time", "", briefTime(item.created_at));
      if (item.created_at) time.dateTime = item.created_at;
      row.append(time, el("span", "", eventDescription(item)));
      container.append(row);
    }
    container.scrollTop = container.scrollHeight;
  }

  async function loadJobEvents(jobId) {
    if (!jobId || state.detailLoading.has(jobId)) return;
    state.detailLoading.add(jobId);
    try {
      const saved = state.events.get(jobId) || { cursor: 0, items: [] };
      let pages = 0, more = false;
      do {
        const data = await api(`/api/collections/${encodeURIComponent(jobId)}/events?after=${saved.cursor}`);
        const items = data.items || [];
        const seen = new Set(saved.items.map(item => item.id));
        saved.items.push(...items.filter(item => !seen.has(item.id)));
        saved.items = saved.items.slice(-100);
        const next = Number(data.next_cursor || saved.cursor);
        more = items.length >= 200 && next > saved.cursor;
        saved.cursor = Math.max(saved.cursor, next);
        pages += 1;
      } while (more && pages < 5);
      state.events.set(jobId, saved);
      renderEvents(jobId);
      if (more && state.selectedJob === jobId) setTimeout(() => loadJobEvents(jobId), 150);
    } catch (error) {
      if (state.selectedJob === jobId) $("#job-events").replaceChildren(el("li", "", error.message));
    } finally { state.detailLoading.delete(jobId); }
  }

  function scheduleJobs(delay = 2000) { clearTimeout(state.jobsTimer); state.jobsTimer = setTimeout(loadJobs, delay); }

  async function loadJobs() {
    if (state.jobsLoading) { state.jobsReloadRequested = true; return; }
    state.jobsLoading = true;
    clearTimeout(state.jobsTimer);
    try {
      const data = await api("/api/collections");
      const jobs = data.items || [];
      const justFinished = jobs.some(job => terminalStatuses.has(job.status) && state.jobs.has(job.id) && !terminalStatuses.has(state.jobs.get(job.id).status));
      state.jobs = new Map(jobs.map(job => [job.id, job]));
      notice("#jobs-error", "");
      renderJobs();
      renderSelectedJob();
      if (state.selectedJob) await loadJobEvents(state.selectedJob);
      if (justFinished) { loadLibraryMetadata(); if (state.view === "library") loadVideos(); }
      if (jobs.some(job => !terminalStatuses.has(job.status))) scheduleJobs();
    } catch (error) {
      notice("#jobs-error", error.message);
      if (!state.jobs.size) renderJobs();
      if ([...state.jobs.values()].some(job => !terminalStatuses.has(job.status))) scheduleJobs(5000);
    } finally {
      state.jobsLoading = false;
      if (state.jobsReloadRequested) { state.jobsReloadRequested = false; scheduleJobs(0); }
    }
  }

  async function loadVideos() {
    const generation = ++state.libraryGeneration;
    notice("#library-error", "");
    $("#library-videos").replaceChildren(loadingState("Đang đọc danh sách video…"));
    $("#library-videos").setAttribute("aria-busy", "true");
    $("#library-prev").disabled = true;
    $("#library-next").disabled = true;
    const params = new URLSearchParams({ page: String(state.page), limit: String(state.limit), q: $("#library-query").value.trim() });
    if ($("#library-channel").value) params.set("channel", $("#library-channel").value);
    try {
      const data = await api(`/api/videos?${params}`);
      if (generation !== state.libraryGeneration) return;
      const items = data.items || [];
      const total = Number(data.total) || 0;
      const container = $("#library-videos");
      container.replaceChildren();
      if (!items.length) container.append(emptyState(total ? "Không có video ở trang này" : "Chưa có video phù hợp", "Thử đổi từ khóa hoặc kênh, hoặc thu thập thêm video.", { label: "Đến trang Thu thập", href: "#collections" }));
      else {
        const table = el("table", "video-table");
        const head = el("thead"); const headRow = el("tr");
        for (const label of ["Video", "Kênh", "Transcript"]) { const cell = el("th", "", label); cell.scope = "col"; headRow.append(cell); }
        head.append(headRow); table.append(head);
        const body = el("tbody");
        for (const item of items) {
          const row = el("tr");
          const video = el("td"); video.append(link(item.title || item.id, videoURL(item.id)));
          const channel = el("td", "", item.channel_title || item.channel_id);
          const transcript = el("td");
          const count = Number(item.transcripts) || 0;
          transcript.append(el("div", "", count ? `${number(count)} transcript` : "Chưa có transcript"));
          for (const language of item.languages || []) transcript.append(el("span", "video-language", language));
          row.append(video, channel, transcript); body.append(row);
        }
        table.append(body); container.append(table);
      }
      const first = total ? (state.page - 1) * state.limit + 1 : 0;
      const last = Math.min(state.page * state.limit, total);
      $("#library-page-description").textContent = total ? `${number(first)}–${number(last)} / ${number(total)} video` : "";
      $("#library-videos").setAttribute("aria-busy", "false");
      $("#library-prev").disabled = state.page <= 1;
      $("#library-next").disabled = state.page * state.limit >= total;
    } catch (error) {
      if (generation !== state.libraryGeneration) return;
      notice("#library-error", error.message);
      $("#library-videos").replaceChildren();
      $("#library-videos").setAttribute("aria-busy", "false");
      $("#library-page-description").textContent = "";
    }
  }

  function optionalNumber(selector) { const value = $(selector).value.trim(); return value ? Number(value) : null; }

  function pathOptions(prefix, fields) {
    const options = {};
    for (const field of fields) { const value = $(`#${prefix}-${field.replaceAll("_", "-")}`)?.value.trim(); if (value) options[field] = value; }
    return options;
  }

  function normalizeCollection(request) {
    const mode = request.mode === "generate" ? "generate" : "direct";
    const result = { target: request.target, mode, language: mode === "direct" ? request.language || "vi" : null, refresh: Boolean(request.refresh) };
    for (const field of ["device", "cookies", "db"]) if (request[field]) result[field] = request[field];
    if (mode === "generate") { result.engine = request.engine || "whisper"; result.engine_model = request.engine_model || "medium"; }
    return result;
  }

  function downloadJSON(value, filename) {
    const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2) + "\n"], { type: "application/json" }));
    const anchor = el("a"); anchor.href = url; anchor.download = filename; anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const logState = { cursor: "", filter: "", source: null, seen: new Set(), generation: 0 };
  function selectedLogJob() { return state.selectedJob; }
  function closeLogStream() {
    if (logState.source) { logState.source.close(); logState.source = null; }
  }
  function appendLogEntry(item) {
    if (!item || (item.id && logState.seen.has(item.id))) return;
    if (item.id) {
      logState.seen.add(item.id);
      if (logState.seen.size > 600) {
        const oldest = logState.seen.values().next().value;
        logState.seen.delete(oldest);
      }
      logState.cursor = item.id;
    }
    const list = $("#log-entries");
    const atBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 35;
    const row = el("li", `log-entry log-${String(item.level || "INFO").toLowerCase()}`);
    const heading = el("div", "log-heading", `${item.timestamp || ""} · ${item.level || "INFO"} · ${item.logger || ""}`);
    row.append(heading, el("pre", "log-message", item.message || ""));
    const excluded = new Set(["id", "timestamp", "level", "logger", "message", "traceback"]);
    const extra = Object.fromEntries(Object.entries(item).filter(([key, value]) => !excluded.has(key) && value !== null));
    if (Object.keys(extra).length || item.traceback) {
      const details = el("details");
      details.append(el("summary", "", "Dữ liệu kèm theo"), el("pre", "log-context", JSON.stringify(extra, null, 2)));
      if (item.traceback) details.append(el("pre", "log-context", item.traceback));
      row.append(details);
    }
    list.append(row);
    while (list.childElementCount > 300) list.firstElementChild.remove();
    if (atBottom) list.scrollTop = list.scrollHeight;
  }
  function syncLogStream() {
    if (!$("#processing-logs").open) { closeLogStream(); return; }
    const selected = $("#log-selected-job").checked ? selectedLogJob() : null;
    if ($("#log-selected-job").checked && !selected) {
      closeLogStream();
      $("#log-entries").replaceChildren();
      logState.cursor = "";
      logState.filter = "";
      logState.seen.clear();
      notice("#logs-error", "Chọn một lượt thu thập ở trang Thu thập để xem nhật ký riêng.");
      return;
    }
    const filter = `${$("#log-level").value}:${selected || ""}`;
    if (filter === logState.filter && logState.source && logState.source.readyState !== EventSource.CLOSED) return;
    closeLogStream();
    if (filter !== logState.filter) {
      logState.filter = filter;
      logState.cursor = "";
      logState.seen.clear();
      $("#log-entries").replaceChildren();
    }
    logState.generation += 1;
    const generation = logState.generation;
    const params = new URLSearchParams({ level: $("#log-level").value, limit: "200" });
    if (logState.cursor) params.set("after", logState.cursor);
    if (selected) params.set("job_id", selected);
    const source = new EventSource(`/api/logs/stream?${params}`);
    logState.source = source;
    source.addEventListener("open", () => {
      if (generation === logState.generation) notice("#logs-error", "");
    });
    source.addEventListener("meta", event => {
      if (generation !== logState.generation) return;
      const data = JSON.parse(event.data || "{}");
      $("#log-file").textContent = `${data.file ? `Tệp: ${data.file}` : ""}${data.truncated ? " · Chỉ hiển thị phần nhật ký gần nhất" : ""}`;
    });
    source.addEventListener("reset", () => {
      if (generation !== logState.generation) return;
      logState.seen.clear();
      $("#log-entries").replaceChildren();
    });
    source.addEventListener("log", event => {
      if (generation !== logState.generation) return;
      appendLogEntry(JSON.parse(event.data));
      notice("#logs-error", "");
    });
    source.addEventListener("error", () => {
      if (generation !== logState.generation) return;
      if (source.readyState === EventSource.CLOSED) notice("#logs-error", "Mất kết nối luồng nhật ký.");
    });
  }

  $("#search-form").addEventListener("submit", search);
  $("#query").addEventListener("keydown", event => { if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("#search-form").requestSubmit(); } });
  $("#collection-form").addEventListener("submit", submitCollection);
  $$("input[name=collection-mode]").forEach(input => input.addEventListener("change", updateMode));
  $("#refresh-jobs").addEventListener("click", loadJobs);
  $("#close-job-detail").addEventListener("click", () => { state.selectedJob = null; renderJobs(); renderSelectedJob(); });
  $("#refresh-library").addEventListener("click", () => { loadLibraryMetadata(); loadVideos(); });
  $("#library-filter-form").addEventListener("submit", event => { event.preventDefault(); state.page = 1; loadVideos(); });
  $("#library-channel").addEventListener("change", () => { state.page = 1; loadVideos(); });
  $("#library-prev").addEventListener("click", () => { if (state.page > 1) { state.page -= 1; loadVideos(); } });
  $("#library-next").addEventListener("click", () => { state.page += 1; loadVideos(); });
  document.addEventListener("keydown", event => { if (event.key === "/" && !event.ctrlKey && !event.metaKey && !event.altKey && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName) && !document.activeElement?.isContentEditable) { event.preventDefault(); if (state.view !== "search") location.hash = "search"; $("#query").focus(); } });
  window.addEventListener("hashchange", setView);
  window.addEventListener("focus", () => { health(); if (state.view === "collections") loadJobs(); });
  window.addEventListener("beforeunload", () => clearTimeout(state.jobsTimer));
  $("#results-download").addEventListener("click", () => downloadJSON(state.lastResults?.results || [], "search-results.json"));
  $("#processing-logs").addEventListener("toggle", syncLogStream);
  for (const selector of ["#log-level", "#log-selected-job"]) $(selector).addEventListener("change", () => { logState.filter = ""; logState.cursor = ""; logState.seen.clear(); closeLogStream(); $("#log-entries").replaceChildren(); syncLogStream(); });
  window.addEventListener("beforeunload", closeLogStream);
  updateMode();
  $("#job-list").replaceChildren(loadingState("Đang đọc danh sách lượt thu thập…"));
  setView();
  health();
  loadLibraryMetadata();
  loadJobs();
})();
