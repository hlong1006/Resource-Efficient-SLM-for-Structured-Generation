'use strict';
const $ = (id) => document.getElementById(id);
const tasks = {
  json: {text: 'Văn bản cần trích xuất', context: 'JSON Schema', type: 'JSON', help: 'Định nghĩa các trường, kiểu dữ liệu và trường bắt buộc.'},
  sql: {text: 'Câu hỏi về dữ liệu', context: 'Database schema', type: 'SQL', help: 'Nhập DDL mô tả bảng và cột. Demo chỉ kiểm tra cú pháp, không chạy SQL.'},
  tool: {text: 'Yêu cầu của người dùng', context: 'Danh sách công cụ', type: 'JSON', help: 'Mảng tools với name, description và parameters theo JSON Schema.'}
};
let task = 'json';
let examples = null;
let busy = false;
let currentOutput = '';
const drafts = {};
let elapsedTimer;

function error(message) {
  $('request-error').textContent = message;
  $('request-error').hidden = !message;
}
function badge(text, kind) {
  $('result-badge').textContent = text;
  $('result-badge').className = `badge ${kind}`;
}
function resetOutput() {
  currentOutput = '';
  $('empty').hidden = false;
  $('output-body').hidden = true;
  $('validation').hidden = true;
  $('history').hidden = true;
  $('copy').disabled = true;
  $('download').disabled = true;
  for (const id of ['latency', 'speed', 'attempts']) $(id).textContent = '—';
  badge('Chưa chạy', 'neutral');
  error('');
}
function displayOutput(output) {
  currentOutput = output;
  let displayed = output;
  if (task !== 'sql') {
    try { displayed = JSON.stringify(JSON.parse(output), null, 2); } catch { /* Keep the exact invalid output visible. */ }
  }
  $('output').textContent = displayed || '(Mô hình trả về output rỗng)';
  $('empty').hidden = true;
  $('output-body').hidden = false;
  $('copy').disabled = !output;
  $('download').disabled = !output;
}
function loadExample() {
  if (!examples || busy) return;
  const example = examples[task];
  $('input-text').value = example.request.text;
  const context = task === 'json' ? example.request.schema_definition : task === 'tool' ? example.request.tools : example.request.database_schema;
  $('context').value = typeof context === 'string' ? context : JSON.stringify(context, null, 2);
  resetOutput();
}
function selectTask(next) {
  if (busy) return;
  drafts[task] = {text: $('input-text').value, context: $('context').value};
  task = next;
  document.querySelectorAll('.task-tab').forEach((button) => {
    const selected = button.dataset.task === task;
    button.classList.toggle('selected', selected);
    button.setAttribute('aria-pressed', String(selected));
  });
  $('text-label').textContent = tasks[task].text;
  $('context-label').textContent = tasks[task].context;
  $('context-type').textContent = tasks[task].type;
  $('output-type').textContent = tasks[task].type;
  $('context-help').textContent = tasks[task].help;
  $('constrained').disabled = task === 'sql';
  if (task === 'sql') $('constrained').checked = false;
  $('constraint-note').textContent = task === 'sql' ? 'Chưa hỗ trợ ràng buộc SQL' : 'Giới hạn token theo schema';
  if (drafts[task]) {
    $('input-text').value = drafts[task].text;
    $('context').value = drafts[task].context;
    resetOutput();
  } else { loadExample(); }
}
async function health() {
  try {
    const response = await fetch('/health', {cache: 'no-store'});
    if (!response.ok) throw new Error('API offline');
    const value = await response.json();
    $('model-name').textContent = value.model_name || 'Không rõ model';
    $('model-mode').textContent = value.mode === 'finetuned' ? 'FINE-TUNED' : 'BASELINE';
    $('model-precision').textContent = value.load_in_4bit ? '4-bit' : 'Không lượng tử 4-bit';
    $('model-detail').textContent = value.mode === 'finetuned'
      ? (value.model_loaded ? 'Đã tải model gốc + adapter fine-tune.' : 'Đã cấu hình adapter; chưa tải trọng số.')
      : 'Model gốc. Chưa cấu hình adapter fine-tune.';
    $('health').className = 'health online';
    $('health-text').textContent = value.model_loaded ? 'API online · Model đã tải' : 'API online · Chưa tải model';
  } catch {
    $('health').className = 'health offline';
    $('health-text').textContent = 'Chưa kết nối API';
  }
}
function setBusy(value) {
  busy = value;
  document.querySelectorAll('#form input, #form textarea, #form select, #generate, #example, #preview, .task-tab').forEach((element) => { element.disabled = value; });
  if (!value && task === 'sql') $('constrained').disabled = true;
  $('generate').setAttribute('aria-busy', String(value));
  document.querySelector('.spinner').hidden = !value;
  $('generate-text').textContent = value ? 'Đang sinh kết quả…' : 'Sinh kết quả';
  if (!value) clearInterval(elapsedTimer);
}
function buildRequest() {
  const text = $('input-text').value.trim();
  if (!text) throw new Error('Hãy nhập văn bản hoặc câu hỏi.');
  const raw = $('context').value.trim();
  if (!raw) throw new Error('Hãy nhập schema hoặc danh sách công cụ.');
  const payload = {task, text, constrained: $('constrained').checked && task !== 'sql', repair_attempts: Number($('repair').value), max_new_tokens: Number($('tokens').value)};
  if (!Number.isInteger(payload.max_new_tokens) || payload.max_new_tokens < 1 || payload.max_new_tokens > 2048) throw new Error('Số token phải là số nguyên từ 1 đến 2048.');
  if (task === 'sql') payload.database_schema = raw;
  else {
    let parsed;
    try { parsed = JSON.parse(raw); } catch (e) { throw new Error(`JSON đầu vào không hợp lệ: ${e.message}`); }
    if (task === 'tool') {
      if (!Array.isArray(parsed) || parsed.some(t => !t || typeof t !== 'object' || typeof (t.function || t).name !== 'string')) throw new Error('Tools phải là một mảng các công cụ có trường name.');
      payload.tools = parsed;
    } else {
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('JSON Schema phải là một object.');
      payload.schema_definition = parsed;
    }
  }
  return payload;
}
$('form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (busy) return;
  let payload;
  try { payload = buildRequest(); } catch (e) { error(e.message); return; }
  resetOutput();
  setBusy(true);
  badge('Đang xử lý', 'warning');
  $('announcement').textContent = 'Đang gọi mô hình, vui lòng chờ.';
  const start = Date.now();
  elapsedTimer = setInterval(() => { $('generate-text').textContent = `Đang xử lý · ${Math.floor((Date.now() - start) / 1000)}s`; }, 1000);
  try {
    const response = await fetch('/generate', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = typeof data.detail === 'string' ? data.detail : data.detail ? JSON.stringify(data.detail) : `HTTP ${response.status}`;
      throw new Error(response.status === 503 ? `Model chưa sẵn sàng. Kiểm tra GPU, cấu hình và đường dẫn adapter trên server.\n${detail}` : detail);
    }
    displayOutput(data.output || '');
    $('result-note').textContent = 'Kết quả sinh bởi model đang cấu hình trên server.';
    const check = data.validation || {};
    const clarify = Boolean(check.clarification);
    badge(clarify ? 'Cần bổ sung dữ kiện' : check.valid ? 'Validation đạt' : 'Validation chưa đạt', clarify ? 'warning' : check.valid ? 'success' : 'danger');
    $('latency').textContent = Number.isFinite(data.latency_seconds) ? `${data.latency_seconds.toFixed(2)} s` : '—';
    $('speed').textContent = Number.isFinite(data.tokens_per_second) ? `${data.tokens_per_second.toFixed(1)} tok/s` : '—';
    $('attempts').textContent = Array.isArray(data.attempts) ? String(data.attempts.length) : '—';
    $('validation').hidden = false;
    $('validation-text').textContent = clarify ? 'Model yêu cầu làm rõ. Đây không phải output tuân thủ schema dữ liệu ban đầu.' : task === 'sql' ? 'Kiểm tra cú pháp và query chỉ đọc; chưa kiểm tra bảng/cột hoặc thực thi trên database.' : task === 'tool' ? 'Kiểm tra action, tên công cụ và kiểu arguments. Không thực thi công cụ và không xác nhận đúng ý định.' : 'Kiểm tra JSON và JSON Schema. Không xác nhận thông tin trích xuất đúng ngữ nghĩa.';
    $('validation-errors').textContent = (check.errors || []).join('\n\n');
    $('validation-errors').hidden = !(check.errors || []).length;
    $('history').hidden = !(data.attempts && data.attempts.length > 1);
    $('history-content').textContent = JSON.stringify(data.attempts || [], null, 2);
    $('announcement').textContent = 'Đã nhận kết quả từ mô hình.';
  } catch (e) {
    error(e instanceof TypeError ? 'Không kết nối được API. Kiểm tra server còn chạy, sau đó thử lại.' : e.message);
    badge('Không hoàn thành', 'danger');
    $('announcement').textContent = 'Có lỗi khi sinh kết quả. Xem thông báo ở khung đầu vào.';
  } finally {
    setBusy(false);
    health();
  }
});
$('preview').addEventListener('click', () => {
  if (!examples || busy) return;
  loadExample();
  displayOutput(examples[task].expected);
  badge('Đáp án mẫu', 'neutral');
  $('result-note').textContent = 'ĐÁP ÁN CÓ SẴN — dữ liệu minh họa đi kèm ví dụ, không phải kết quả model vừa sinh. Không có số đo thời gian hoặc tốc độ.';
  $('announcement').textContent = 'Đang hiển thị đáp án mẫu có sẵn, không gọi mô hình.';
});
$('example').addEventListener('click', loadExample);
$('health').addEventListener('click', health);
document.querySelectorAll('.task-tab').forEach(button => button.addEventListener('click', () => selectTask(button.dataset.task)));
$('copy').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(currentOutput);
    $('copy').textContent = 'Đã sao chép';
    setTimeout(() => { $('copy').textContent = 'Sao chép'; }, 1600);
  } catch { error('Trình duyệt không cho phép sao chép. Bạn có thể chọn output hoặc dùng Tải xuống.'); }
});
$('download').addEventListener('click', () => {
  const blob = new Blob([currentOutput], {type: 'text/plain;charset=utf-8'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  let extension = 'txt';
  if (task === 'sql') extension = 'sql';
  else { try { JSON.parse(currentOutput); extension = 'json'; } catch { /* Invalid JSON stays .txt. */ } }
  a.download = `structgen-${task}.${extension}`;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
async function init() {
  health();
  try {
    const response = await fetch('/static/examples.json');
    if (!response.ok) throw new Error('Không tải được các ví dụ.');
    examples = await response.json();
    loadExample();
  } catch (e) { error(e.message); }
}
init();
