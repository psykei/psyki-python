document.querySelectorAll('.copy').forEach((button) => {
  button.addEventListener('click', async () => {
    const code = button.closest('.block').querySelector('code');
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = 'Copied ✓';
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(code);
      button.textContent = 'Selected';
    }
    setTimeout(() => {
      button.textContent = 'Copy';
    }, 2000);
  });
});

const byId = (id) => document.getElementById(id);
const percent = (value) => (value * 100).toFixed(2) + '%';

function showTest(row, choice) {
  const { mean } = row;
  for (const group of ['female', 'male']) {
    const rate = mean[group + '_rate'];
    byId(group).textContent = percent(rate);
    byId(group + '-bar').style.width = percent(rate / 0.3);
  }
  byId('accuracy').textContent = percent(mean.accuracy);
  byId('gap').textContent = (100 * mean.gap).toFixed(2) + ' pp';
  byId('dp').textContent = mean.dp.toFixed(5);
  byId('model').textContent =
    (choice === 'selected' ? 'FaUCI' : 'Baseline') + ' · λ = ' + row.lambda.toFixed(2);
  for (const button of document.querySelectorAll('.comparison button'))
    button.setAttribute('aria-pressed', String(button.id === choice));
}

function showValidation(data) {
  const svg = byId('frontier').querySelector('svg');
  const body = byId('settings').querySelector('tbody');
  function add(tag, attrs, label = '') {
    const shape = document.createElementNS(svg.namespaceURI, tag);
    for (const [name, value] of Object.entries(attrs)) shape.setAttribute(name, value);
    shape.textContent = label;
    svg.append(shape);
  }
  const x = (dp) => 75 + 3850 * dp;
  const y = (accuracy) => 214 - 11600 * (accuracy - 0.84);
  for (const a of [0.84, 0.845, 0.85, 0.855]) {
    add('line', { x1: x(0), x2: x(0.1), y1: y(a), y2: y(a), stroke: 'var(--line)' });
    add('text', { x: 33, y: y(a) + 5 }, (a * 100).toFixed(1) + '%');
  }
  for (const d of [0, 0.02, 0.04, 0.06, 0.08, 0.1]) add('text', { x: x(d), y: 243 }, d.toFixed(2));
  const frontier = data.validation.filter((r) => r.pareto).sort((a, b) => a.mean.dp - b.mean.dp);
  add('polyline', {
    points: frontier.map(({ mean }) => x(mean.dp) + ',' + y(mean.accuracy)).join(' '),
    fill: 'none',
    stroke: 'var(--accent)',
    'stroke-width': 2
  });
  for (const row of data.validation) {
    const { mean } = row;
    const pos = { cx: x(mean.dp), cy: y(mean.accuracy) };
    add('circle', {
      ...pos,
      r: 5,
      fill: row.pareto ? 'var(--accent)' : 'white',
      stroke: 'var(--accent)',
      'stroke-width': 2
    });
    if (row.id === data.selection.selected)
      add('circle', { ...pos, r: 12, fill: 'none', stroke: 'var(--ink)', 'stroke-width': 2 });
    const tr = body.insertRow();
    for (const value of [
      row.width + (row.pareto ? ' ★' : ''),
      row.lambda.toFixed(2),
      percent(mean.accuracy),
      mean.dp.toFixed(5)
    ])
      tr.insertCell().textContent = value;
  }
  byId('settings').hidden = false;
  byId('frontier').hidden = false;
}

async function setup() {
  const response = await fetch('adult_pareto.json');
  if (!response.ok) throw new Error('Missing benchmark');
  const data = await response.json();
  for (const choice of ['baseline', 'selected']) {
    const row = data.test.find((r) => r.id === data.selection[choice]);
    byId(choice).addEventListener('click', () => showTest(row, choice));
    if (choice === 'selected') showTest(row, choice);
  }
  document.querySelector('.comparison').hidden = false;
  showValidation(data);
}
setup().catch(() => {
  byId('model').textContent = 'Saved FaUCI result · λ = 0.50';
});

// Rows from the training file, using the UCI suit codes 1–4.
const hands = [
  [923, 1, 6, 1, 5, 1, 1, 1, 9, 1, 12],
  [11, 1, 1, 2, 1, 3, 9, 1, 5, 2, 3],
  [74, 4, 8, 4, 4, 4, 2, 4, 1, 4, 7],
  [12, 2, 6, 2, 1, 4, 13, 2, 4, 4, 9]
];
const suits = ['', 'hearts', 'spades', 'diamonds', 'clubs'];
let index = 0;
function deal() {
  index = (index + 1) % hands.length;
  const [row, ...cards] = hands[index];
  const labels = [];
  const nodes = [];
  for (let i = 0; i < cards.length; i += 2) {
    const suit = cards[i];
    const rank = cards[i + 1];
    const card = document.createElement('span');
    card.textContent = { 1: 'A', 11: 'J', 12: 'Q', 13: 'K' }[rank] || rank;
    labels.push(card.textContent + ' of ' + suits[suit]);
    const symbol = document.createElement('i');
    symbol.textContent = ['', '♥', '♠', '♦', '♣'][suit];
    if (suit === 1 || suit === 3) card.className = 'red';
    card.append(symbol);
    nodes.push(card);
  }
  byId('cards').replaceChildren(...nodes);
  byId('cards').setAttribute('aria-label', labels.join(', '));
  const same = cards.every((value, i) => i % 2 === 1 || value === cards[0]);
  byId('verdict').textContent = same ? 'Yes · All ' + suits[cards[0]] : 'No · Mixed suits';
  byId('record').textContent = 'UCI row ' + row;
}
byId('deal').hidden = false;
byId('deal').addEventListener('click', deal);
const choices = document.querySelector('.choices');
const initialFlow = byId('flow').innerHTML;
const initialText = byId('explain').innerHTML;
for (const button of choices.querySelectorAll('button')) {
  button.addEventListener('click', () => {
    const kins = button.id === 'kins';
    byId('kins').setAttribute('aria-pressed', String(kins));
    byId('kill').setAttribute('aria-pressed', String(!kins));
    byId('flow').innerHTML = kins
      ? initialFlow
      : 'Scores<span>→</span><b>Rule adjustment</b><span>→</span>Loss';
    byId('explain').innerHTML = kins
      ? initialText
      : '<strong>Constraining.</strong> KILL checks the scores against the rule before the loss is computed. The constraint layer can be removed after training.';
  });
}
choices.hidden = false;
byId('adult-demo')
  .querySelector('a')
  .addEventListener('click', () => {
    byId('reproduce').open = true;
  });
