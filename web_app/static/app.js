/* ============================================================
   FraudGuard AI – Frontend Logic
   ============================================================ */

'use strict';

// ── Currency configuration ─────────────────────────────────────
// rate        : how many [currency units] = 1 USD
// unit_money  : display label for monetary input fields
// unit_price  : display label for stock-price field (prcc_f)
// factor_money: converts 1 input unit → million USD
// factor_price: converts 1 input unit → USD/share
const CURRENCIES = {
  USD: { name: 'USD', rate: 1,       unit_money: 'tr. USD',    unit_price: 'USD/CP', factor_money: 1,           factor_price: 1        },
  VND: { name: 'VND', rate: 25450,   unit_money: 'tỷ VND',     unit_price: 'VND/CP', factor_money: 1000/25450,  factor_price: 1/25450  },
  EUR: { name: 'EUR', rate: 0.92,    unit_money: 'tr. EUR',    unit_price: 'EUR/CP', factor_money: 1/0.92,      factor_price: 1/0.92   },
  GBP: { name: 'GBP', rate: 0.79,    unit_money: 'tr. GBP',    unit_price: 'GBP/CP', factor_money: 1/0.79,      factor_price: 1/0.79   },
  JPY: { name: 'JPY', rate: 154,     unit_money: '億 JPY',     unit_price: 'JPY/CP', factor_money: 100/154,     factor_price: 1/154    },
  CNY: { name: 'CNY', rate: 7.24,    unit_money: '亿 CNY',     unit_price: 'CNY/CP', factor_money: 100/7.24,    factor_price: 1/7.24   },
  KRW: { name: 'KRW', rate: 1380,    unit_money: '억 KRW',     unit_price: 'KRW/CP', factor_money: 100/1380,    factor_price: 1/1380   },
  SGD: { name: 'SGD', rate: 1.35,    unit_money: 'tr. SGD',    unit_price: 'SGD/CP', factor_money: 1/1.35,      factor_price: 1/1.35   },
  AUD: { name: 'AUD', rate: 1.52,    unit_money: 'tr. AUD',    unit_price: 'AUD/CP', factor_money: 1/1.52,      factor_price: 1/1.52   },
  CAD: { name: 'CAD', rate: 1.36,    unit_money: 'tr. CAD',    unit_price: 'CAD/CP', factor_money: 1/1.36,      factor_price: 1/1.36   },
  THB: { name: 'THB', rate: 36.5,    unit_money: 'ล้าน THB',  unit_price: 'THB/CP', factor_money: 1/36.5,      factor_price: 1/36.5   },
  INR: { name: 'INR', rate: 83.5,    unit_money: 'cr. INR',    unit_price: 'INR/CP', factor_money: 10/83.5,     factor_price: 1/83.5   },
};

function getActiveCurrency() {
  const sel = document.getElementById('currency');
  return CURRENCIES[sel ? sel.value : 'USD'] || CURRENCIES.USD;
}

// ── Currency change handler ────────────────────────────────────
function onCurrencyChange() {
  const cur = getActiveCurrency();

  // Update monetary unit badges
  document.querySelectorAll('.unit[data-unit-type="money"]').forEach(el => {
    el.textContent = cur.unit_money;
  });
  // Update price unit badge
  document.querySelectorAll('.unit[data-unit-type="price"]').forEach(el => {
    el.textContent = cur.unit_price;
  });

  // Update panel subtitle
  const subtitle = document.querySelector('.panel-header p');
  if (subtitle) {
    if (cur.name === 'USD') {
      subtitle.textContent = 'Đơn vị: triệu USD (tr. USD)';
    } else {
      subtitle.textContent =
        `Đơn vị nhập: ${cur.unit_money} \u2022 Tự động quy đổi sang USD trước khi phân tích`;
    }
  }

  // Update exchange rate hint
  const hint = document.getElementById('rate-hint');
  if (hint) {
    if (cur.name === 'USD') {
      hint.textContent = 'Tỷ giá tham khảo (quy đổi sang USD)';
    } else {
      const rateStr = cur.rate >= 1000
        ? cur.rate.toLocaleString('en-US')
        : cur.rate.toString();
      hint.textContent = `\u2248 1 USD = ${rateStr} ${cur.name} (tỷ giá tham khảo)`;
    }
  }
}

// ── State ──────────────────────────────────────────────────────
let currentTab = 0;
const TOTAL_TABS = 4;
let gaugeChart = null;
let featChart  = null;

// ── Initialisation ─────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  buildTabDots();
  updateTabUI();
  checkApiHealth();
  onCurrencyChange(); // set initial labels
});

// ── API Health ─────────────────────────────────────────────────
async function checkApiHealth() {
  try {
    const r = await fetch('/api/health');
    if (!r.ok) throw new Error('not ok');
    const d = await r.json();
    if (!d.model_loaded) {
      showToast('Model đang khởi động, vui lòng thử lại sau...', 'warn');
    }
  } catch {
    showToast('Không thể kết nối tới server backend.', 'error');
  }
}

// ── Tab Logic ─────────────────────────────────────────────────
function buildTabDots() {
  const container = document.getElementById('tab-dots');
  container.innerHTML = '';
  for (let i = 0; i < TOTAL_TABS; i++) {
    const d = document.createElement('div');
    d.className = 'tab-dot' + (i === 0 ? ' active' : '');
    d.onclick = () => goToTab(i);
    container.appendChild(d);
  }
}

function goToTab(idx) {
  currentTab = idx;
  updateTabUI();
}

function changeTab(delta) {
  const next = currentTab + delta;
  if (next < 0 || next >= TOTAL_TABS) return;
  currentTab = next;
  updateTabUI();
}

function updateTabUI() {
  document.querySelectorAll('.tab-pane').forEach((p, i) => {
    p.classList.toggle('active', i === currentTab);
  });
  document.querySelectorAll('.tab-btn').forEach((b, i) => {
    b.classList.toggle('active', i === currentTab);
  });
  document.querySelectorAll('.tab-dot').forEach((d, i) => {
    d.classList.toggle('active', i === currentTab);
  });
  document.getElementById('btn-prev').disabled = currentTab === 0;

  const isLast = currentTab === TOTAL_TABS - 1;
  document.getElementById('btn-next').style.display   = isLast ? 'none' : '';
  document.getElementById('submit-row').style.display = isLast ? 'block' : 'none';
}

// Tab buttons click
document.querySelectorAll('.tab-btn').forEach((btn, i) => {
  btn.addEventListener('click', () => goToTab(i));
});

// ── Collect Form Data (with currency conversion) ───────────────
function collectFormData() {
  const cur = getActiveCurrency();

  // Raw input value (in the selected currency's native unit)
  const raw = (id) => {
    const el = document.getElementById(id);
    const v = parseFloat(el ? el.value : 0);
    return isNaN(v) ? 0 : v;
  };

  // Monetary fields: convert to million USD
  const money  = (id) => raw(id) * cur.factor_money;
  // Stock price: convert to USD per share
  const price  = (id) => raw(id) * cur.factor_price;
  // Shares outstanding: no currency conversion (unit = thousands of shares)
  const shares = (id) => raw(id);

  return {
    company_name: document.getElementById('company_name').value.trim() || 'Công ty Ẩn danh',
    fiscal_year:  parseInt(document.getElementById('fiscal_year').value) || 2023,
    // Tab 0 – Assets (monetary)
    act:    money('act'),
    at:     money('at'),
    che:    money('che'),
    invt:   money('invt'),
    ivst:   money('ivst'),
    rect:   money('rect'),
    ppegt:  money('ppegt'),
    ivao:   money('ivao'),
    ceq:    money('ceq'),
    // Tab 1 – Liabilities (monetary)
    ap:     money('ap'),
    lct:    money('lct'),
    lt:     money('lt'),
    dlc:    money('dlc'),
    dltt:   money('dltt'),
    pstk:   money('pstk'),
    txp:    money('txp'),
    // Tab 2 – Income (monetary)
    sale:   money('sale'),
    cogs:   money('cogs'),
    ib:     money('ib'),
    ni:     money('ni'),
    dp:     money('dp'),
    txt:    money('txt'),
    xint:   money('xint'),
    // Tab 3 – Capital & Market
    csho:   shares('csho'),   // thousands of shares — no conversion
    dltis:  money('dltis'),
    sstk:   money('sstk'),
    re:     money('re'),
    prcc_f: price('prcc_f'),  // price per share
  };
}

// ── Submit ────────────────────────────────────────────────────
async function submitAnalysis() {
  const btn = document.getElementById('btn-submit');
  const label = document.getElementById('submit-label');

  btn.disabled = true;
  label.textContent = 'Đang phân tích…';

  showLoadingState();

  try {
    const payload = collectFormData();
    const resp = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${resp.status}`);
    }

    const data = await resp.json();
    renderResult(data);

  } catch (e) {
    showErrorState(e.message);
    showToast('Lỗi: ' + e.message, 'error');
  } finally {
    btn.disabled = false;
    label.textContent = 'Phân tích ngay';
  }
}

// ── Loading / Error States ────────────────────────────────────
function showLoadingState() {
  document.getElementById('result-placeholder').style.display = 'none';
  document.getElementById('result-loading').style.display     = '';
  document.getElementById('result-content').style.display     = 'none';
}

function showErrorState(msg) {
  document.getElementById('result-loading').style.display = 'none';
  document.getElementById('result-placeholder').style.display = '';
  document.querySelector('.placeholder-icon').textContent = '\u274c';
  document.querySelector('.result-placeholder h3').textContent = 'Có lỗi xảy ra';
  document.querySelector('.result-placeholder p').textContent = msg;
}

// ── Render Result ─────────────────────────────────────────────
function renderResult(data) {
  document.getElementById('result-loading').style.display     = 'none';
  document.getElementById('result-placeholder').style.display = 'none';
  document.getElementById('result-content').style.display     = '';

  const pct  = data.fraud_probability_pct;
  const prob = data.fraud_probability;
  const cls  = data.risk_cls;

  // Company header
  document.getElementById('res-company').textContent = data.company_name;
  document.getElementById('res-year').textContent    = data.fiscal_year;

  const badge = document.getElementById('res-badge');
  badge.textContent = 'Rủi ro ' + data.risk_level;
  badge.className   = 'result-badge ' + cls;

  document.getElementById('res-pct').textContent = pct.toFixed(1) + '%';

  const verdictCfg = {
    critical: { icon: '\ud83d\udea8', text: 'PHÁT HIỆN DẤU HIỆU GIAN LẬN', color: '#ef4444' },
    high:     { icon: '\u26a0\ufe0f', text: 'RỦI RO GIAN LẬN CAO',          color: '#f97316' },
    medium:   { icon: '\ud83d\udd0d', text: 'CẦN ĐIỀU TRA THÊM',            color: '#eab308' },
    low:      { icon: '\u2705',       text: 'KHÔNG PHÁT HIỆN BẤT THƯỜNG',   color: '#22c55e' },
  };
  const vc = verdictCfg[cls] || verdictCfg.low;
  document.getElementById('res-verdict-icon').textContent = vc.icon;
  const vt = document.getElementById('res-verdict-text');
  vt.textContent = vc.text;
  vt.style.color = vc.color;

  const marker = document.getElementById('res-risk-marker');
  marker.style.left       = Math.min(Math.max(pct, 2), 98) + '%';
  marker.style.background = vc.color;

  renderRecommendation(cls, pct, data.shap_values && data.shap_values.length ? data.shap_values : data.top_features);
  renderGauge(prob, vc.color);
  // Prefer SHAP per-sample values; fallback to global feature importance
  if (data.shap_values && data.shap_values.length) {
    renderShapChart(data.shap_values);
  } else {
    renderFeatureChart(data.top_features);
  }

  if (window.innerWidth <= 900) {
    document.getElementById('result-content').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

// ── Gauge Chart ───────────────────────────────────────────────
function renderGauge(prob, color) {
  const canvas = document.getElementById('gauge-chart');
  if (gaugeChart) gaugeChart.destroy();

  gaugeChart = new Chart(canvas.getContext('2d'), {
    type: 'doughnut',
    data: {
      datasets: [{
        data: [prob * 100, 100 - prob * 100],
        backgroundColor: [color, 'rgba(255,255,255,0.06)'],
        borderWidth: 0,
        circumference: 180,
        rotation: 270,
      }],
    },
    options: {
      responsive: false,
      maintainAspectRatio: false,
      cutout: '72%',
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
      animation: { duration: 1200, easing: 'easeOutQuart' },
    },
  });
}

// ── Feature Importance Chart ──────────────────────────────────
function renderFeatureChart(features) {
  const canvas = document.getElementById('feat-chart');
  if (featChart) featChart.destroy();

  const top    = features.slice(0, 10).reverse();
  const labels = top.map(f => {
    const vn = f.label.split(' (')[0];
    return vn.length > 28 ? vn.slice(0, 26) + '\u2026' : vn;
  });
  const values = top.map(f => +(f.importance * 100).toFixed(3));
  const maxVal = Math.max(...values);

  featChart = new Chart(canvas.getContext('2d'), {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: values.map(v => {
          const t = v / maxVal;
          const r = Math.round(59  + (139 - 59)  * t);
          const g = Math.round(130 + (92  - 130) * t);
          const b = 246;
          return `rgba(${r},${g},${b},0.75)`;
        }),
        borderColor: 'transparent',
        borderRadius: 5,
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: ctx => ` Tầm quan trọng: ${ctx.parsed.x.toFixed(3)}%` } },
      },
      scales: {
        x: { grid: { color: 'rgba(255,255,255,0.04)' }, ticks: { color: '#64748b', font: { size: 11 } } },
        y: { grid: { display: false },                  ticks: { color: '#94a3b8', font: { size: 11 } } },
      },
      animation: { duration: 900 },
    },
  });
}

// ── Recommendation ────────────────────────────────────────────
function renderRecommendation(cls, pct, topFeatures) {
  const top3 = topFeatures.slice(0, 3).map(f => f.label.split(' (')[0]);

  const configs = {
    critical: {
      intro: `Xác suất gian lận <strong>${pct.toFixed(1)}%</strong> \u2014 mức <strong>RẤT CAO</strong>. Mô hình phát hiện nhiều dấu hiệu bất thường nghiêm trọng trong báo cáo tài chính.`,
      steps: [
        'Thực hiện kiểm toán đặc biệt toàn diện ngay lập tức',
        'Xem xét và đối chiếu hồ sơ gốc của tất cả giao dịch lớn',
        'Báo cáo lên Hội đồng quản trị và Ủy ban kiểm toán',
        'Cân nhắc mời cơ quan quản lý hoặc bên thứ ba điều tra độc lập',
        'Đình chỉ phê duyệt báo cáo tài chính cho đến khi điều tra xong',
      ],
    },
    high: {
      intro: `Xác suất gian lận <strong>${pct.toFixed(1)}%</strong> \u2014 mức <strong>CAO</strong>. Một số chỉ số tài chính có dấu hiệu đáng lo ngại.`,
      steps: [
        'Mở rộng phạm vi kiểm toán, tăng cỡ mẫu kiểm tra',
        'Áp dụng các thủ tục kiểm toán phân tích chuyên sâu',
        'Phỏng vấn Ban lãnh đạo về các khoản mục bất thường',
        'Kiểm tra chứng từ gốc của các giao dịch trọng yếu',
        'Theo dõi sát sao trong kỳ kiểm toán tiếp theo',
      ],
    },
    medium: {
      intro: `Xác suất gian lận <strong>${pct.toFixed(1)}%</strong> \u2014 mức <strong>TRUNG BÌNH</strong>. Cần điều tra thêm một số lĩnh vực để kết luận chính xác.`,
      steps: [
        'Tăng cường thủ tục kiểm toán tại các khu vực được gắn cờ',
        'Thực hiện phân tích xu hướng các chỉ số tài chính qua các năm',
        'Đánh giá lại hệ thống kiểm soát nội bộ',
        'Ghi chép đầy đủ lý do cho các ước tính kế toán bất thường',
      ],
    },
    low: {
      intro: `Xác suất gian lận <strong>${pct.toFixed(1)}%</strong> \u2014 mức <strong>THẤP</strong>. Không phát hiện dấu hiệu gian lận rõ ràng.`,
      steps: [
        'Áp dụng các thủ tục kiểm toán tiêu chuẩn thông thường',
        'Duy trì xét lại định kỳ các ước tính và chính sách kế toán',
        'Tiếp tục theo dõi trong các kỳ tiếp theo',
      ],
    },
  };

  const cfg      = configs[cls] || configs.low;
  const stepsHtml = cfg.steps.map(s => `<li>${s}</li>`).join('');
  const topHtml   = top3.map(t => `<strong>${t}</strong>`).join(', ');

  document.getElementById('rec-content').innerHTML = `
    <p>${cfg.intro}</p>
    <p style="margin-top:10px">Yếu tố ảnh hưởng chính: ${topHtml}.</p>
    <ul style="margin-top:10px">${stepsHtml}</ul>
  `;
}

// ── Toast Notification ────────────────────────────────────────
function showToast(message, type = 'info') {
  let toast = document.getElementById('toast');
  if (!toast) {
    toast = document.createElement('div');
    toast.id = 'toast';
    Object.assign(toast.style, {
      position: 'fixed', bottom: '24px', right: '24px', zIndex: '9999',
      padding: '14px 20px', borderRadius: '10px', maxWidth: '360px',
      fontSize: '0.875rem', fontWeight: '600', fontFamily: 'inherit',
      boxShadow: '0 8px 32px rgba(0,0,0,0.4)',
      transition: 'opacity 0.3s, transform 0.3s',
      transform: 'translateY(10px)', opacity: '0',
    });
    document.body.appendChild(toast);
  }

  const colors = {
    info:  { bg: 'rgba(59,130,246,0.9)',  text: '#fff' },
    warn:  { bg: 'rgba(234,179,8,0.9)',   text: '#000' },
    error: { bg: 'rgba(239,68,68,0.9)',   text: '#fff' },
  };
  const c = colors[type] || colors.info;
  toast.textContent      = message;
  toast.style.background = c.bg;
  toast.style.color      = c.text;

  requestAnimationFrame(() => {
    toast.style.opacity   = '1';
    toast.style.transform = 'translateY(0)';
  });
  setTimeout(() => {
    toast.style.opacity   = '0';
    toast.style.transform = 'translateY(10px)';
  }, 4000);
}

// ── Auto-clear zero on focus ──────────────────────────────────
document.addEventListener('focusin', (e) => {
  const el = e.target;
  if (el.tagName === 'INPUT' && el.type === 'number' && parseFloat(el.value) === 0) {
    el.value = '';
  }
});

document.addEventListener('focusout', (e) => {
  const el = e.target;
  if (el.tagName === 'INPUT' && el.type === 'number' && el.value.trim() === '') {
    el.value = '0';
  }
});

// ── SHAP Chart (per-sample explanation) ──────────────────────
function renderShapChart(shapValues) {
  const canvas = document.getElementById('feat-chart');
  if (featChart) featChart.destroy();

  // Top 12 by |SHAP| (already sorted by backend)
  const top = shapValues.slice(0, 12).reverse();
  const labels = top.map(f => {
    const vn = f.label.split(' (')[0];
    return vn.length > 28 ? vn.slice(0, 26) + '…' : vn;
  });
  const values = top.map(f => +f.shap.toFixed(5));

  // Màu: đỏ = đẩy về fraud (SHAP > 0), xanh = đẩy về safe (SHAP < 0)
  const bgColors = values.map(v =>
    v >= 0 ? 'rgba(239,68,68,0.75)' : 'rgba(34,197,94,0.75)'
  );

  featChart = new Chart(canvas.getContext('2d'), {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: bgColors,
        borderColor: 'transparent',
        borderRadius: 5,
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        title: {
          display: true,
          text: 'SHAP — Đỏ: tăng rủi ro | Xanh: giảm rủi ro',
          color: '#94a3b8',
          font: { size: 11 },
        },
        tooltip: {
          callbacks: {
            label: ctx => {
              const sign = ctx.parsed.x >= 0 ? '▲ tăng rủi ro' : '▼ giảm rủi ro';
              return ` SHAP: ${ctx.parsed.x.toFixed(5)} (${sign})`;
            },
          },
        },
      },
      scales: {
        x: {
          grid: { color: 'rgba(255,255,255,0.04)' },
          ticks: { color: '#64748b', font: { size: 11 } },
        },
        y: {
          grid: { display: false },
          ticks: { color: '#94a3b8', font: { size: 11 } },
        },
      },
      animation: { duration: 900 },
    },
  });
}

// ── Keyboard shortcut: Ctrl+Enter submits ────────────────────
document.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && e.ctrlKey) submitAnalysis();
});
