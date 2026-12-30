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

byId('adult-demo')
  .querySelector('a')
  .addEventListener('click', () => {
    byId('reproduce').open = true;
  });

const precision = new Intl.NumberFormat('en-US', { style: 'percent', minimumFractionDigits: 3 })
  .format;
const methods = ['baseline', 'kill', 'kins'];
const descriptions = {
  kill: [
    'Constraining',
    'KILL adds a penalty when a score conflicts with a rule. At test time the network predicts on its own.'
  ],
  kins: [
    'Structuring',
    'KINS adds rule signals to the first hidden layer. The network can still use them when it predicts.'
  ]
};

function comparison(models, method, testRows) {
  const name = method.toUpperCase();
  const differences = models[method].runs.map((run, i) =>
    Math.round((run.accuracy - models.baseline.runs[i].accuracy) * testRows)
  );
  const wins = differences.filter((d) => d > 0).length;
  return {
    summary: `${name} made fewer errors than the baseline in ${wins} of ${differences.length} runs.`,
    average: differences.reduce((sum, d) => sum + d, 0) / differences.length
  };
}

function showRecall({ metadata, models }) {
  const table = byId('recall');
  function addRow(section, label, count, values) {
    const row = section.insertRow();
    const header = document.createElement('th');
    header.scope = 'row';
    header.textContent = label;
    row.append(header);
    if (count) {
      const sampleSize = document.createElement('small');
      sampleSize.textContent = count + ' hands';
      header.append(sampleSize);
    }
    for (const value of values) row.insertCell().textContent = value;
  }
  metadata.classes.forEach((name, i) => {
    addRow(
      table.tBodies[0],
      name,
      metadata.support[i].toLocaleString('en-US'),
      methods.map((m) => percent(models[m].mean.recall[i]))
    );
  });
  addRow(
    table.tFoot,
    'Accuracy',
    '',
    methods.map((m) => precision(models[m].mean.accuracy))
  );
  addRow(
    table.tFoot,
    'Macro F1',
    '',
    methods.map((m) => models[m].mean.macro_f1.toFixed(4))
  );
  const runs = byId('errors').tBodies[0];
  metadata.seeds.forEach((seed, i) => {
    const row = runs.insertRow();
    const label = document.createElement('th');
    label.textContent = seed;
    label.scope = 'row';
    row.append(label);
    for (const method of methods) {
      const errors = Math.round((1 - models[method].runs[i].accuracy) * metadata.test_rows);
      row.insertCell().textContent = errors.toLocaleString('en-US');
    }
  });
  const { average, summary } = comparison(models, 'kill', metadata.test_rows);
  const change = Math.abs(average).toLocaleString('en-US', { maximumFractionDigits: 1 });
  const result = average === 0
    ? 'KILL and the baseline made the same number of errors on average.'
    : `Across all runs, that amounts to ${change} ${average > 0 ? 'fewer' : 'more'} errors per million hands on average.`;
  byId('kill-comparison').textContent = `${summary} ${result}`;
  byId('breakdown').hidden = false;
}

function showCards(hand) {
  const labels = [];
  const cards = hand.cards.map(([suit, rank]) => {
    const card = document.createElement('span');
    card.textContent = { 1: 'A', 11: 'J', 12: 'Q', 13: 'K' }[rank] || rank;
    labels.push(card.textContent + ' of ' + ['', 'hearts', 'spades', 'diamonds', 'clubs'][suit]);
    const symbol = document.createElement('i');
    symbol.textContent = ['', '♥', '♠', '♦', '♣'][suit];
    if (suit === 1 || suit === 3) card.className = 'red';
    card.append(symbol);
    return card;
  });
  byId('cards').replaceChildren(...cards);
  byId('cards').setAttribute('aria-label', labels.join(', '));
  byId('record').textContent = 'Test row ' + hand.row;
}

function showPrediction(cell, label, correct) {
  const mark = document.createElement('span');
  mark.setAttribute('role', 'img');
  mark.setAttribute('aria-label', correct ? 'Correct' : 'Incorrect');
  mark.textContent = correct ? '✓' : '×';
  cell.className = correct ? 'hit' : 'miss';
  cell.replaceChildren(mark, ' ' + label);
}

function showScores(classes, hand, method) {
  byId('score-method').textContent = method.toUpperCase();
  const body = document.querySelector('.scores tbody');
  body.replaceChildren();
  classes.forEach((name, i) => {
    const row = body.insertRow();
    const header = document.createElement('th');
    header.textContent = name;
    header.scope = 'row';
    row.append(header);
    for (const net of ['baseline', method]) {
      const cell = row.insertCell();
      const score = hand[net].scores[i];
      cell.textContent = 0 < score && score < 0.0001 ? '<0.01%' : percent(score);
      cell.style.setProperty('--score', percent(score));
      if (i === hand[net].predicted) cell.className = 'picked';
    }
  });
}

async function setupPoker() {
  const response = await fetch('poker_comparison.json?v=8');
  if (!response.ok) throw new Error('Missing predictions');
  const data = await response.json();
  if (data.metadata.kill_formula !== 'additive' || !data.metadata.input_sha256 ||
      data.metadata.sample_seed !== 42 || data.metadata.seeds.length !== 30) {
    throw new Error('Outdated poker results');
  }
  const {
    models,
    hands,
    metadata: { classes }
  } = data;
  showRecall(data);
  const selector = byId('hand');
  classes.forEach((label, i) => selector.add(new Option(label, i)));
  // The two examples in the benchmark show opposite outcomes from seed 42.
  const examples = document.querySelectorAll('#benchmark [data-hand-row]');
  const rowIndex = (link) => hands.findIndex((h) => h.row === Number(link.dataset.handRow));
  let index = Math.max(0, rowIndex(examples[0]));
  for (const link of examples) {
    link.addEventListener('click', () => {
      const match = rowIndex(link);
      if (match < 0) return;
      index = match;
      byId('kill').checked = true;
      display();
    });
  }
  function display() {
    const hand = hands[index];
    const method = document.querySelector('input[name=injector]:checked').value;
    const [strategy, explanation] = descriptions[method];
    const title = document.createElement('strong');
    title.textContent = strategy + '. ';
    byId('explain').replaceChildren(title, explanation);
    selector.value = String(hand.actual);
    showCards(hand);
    byId('method').textContent = method.toUpperCase();
    byId('model-wins').textContent = comparison(models, method, data.metadata.test_rows).summary;
    for (const [prefix, model] of [
      ['base', 'baseline'],
      ['rule', method]
    ]) {
      const { predicted } = hand[model];
      showPrediction(byId(prefix + '-pick'), classes[predicted], predicted === hand.actual);
      byId(prefix + '-accuracy').textContent = precision(models[model].mean.accuracy);
    }
    byId('announcement').textContent = [
      byId('cards').getAttribute('aria-label'),
      'Actual hand ' + classes[hand.actual],
      'Baseline predicts ' + classes[hand.baseline.predicted],
      method.toUpperCase() + ' predicts ' + classes[hand[method].predicted],
      explanation
    ].join('. ');
    showScores(classes, hand, method);
  }
  for (const [id, delta] of [
    ['previous', -1],
    ['deal', 1]
  ]) {
    byId(id).addEventListener('click', () => {
      index = (index + delta + hands.length) % hands.length;
      display();
    });
  }
  selector.addEventListener('change', () => {
    index = hands.findIndex((h) => h.actual === Number(selector.value));
    display();
  });
  document.querySelector('.injectors').addEventListener('change', display);
  document.querySelector('#poker a[href="#benchmark"]').addEventListener('click', () => {
    byId('benchmark').open = true;
  });
  display();
  byId('poker').hidden = byId('browse').hidden = false;
  byId('fallback').hidden = true;
}

setupPoker().catch(() => {
  byId('fallback').hidden = false;
});
