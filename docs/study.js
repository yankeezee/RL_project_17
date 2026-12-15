'use strict';
const $ = id => document.getElementById(id);
const video = document.querySelector('video');
const pct = n => n.toFixed(2) + '%';
const pp = n => (n > 0 ? '+' : '') + n.toFixed(2).replace('-', '−');
const row = (label, level, style, max = 100) =>
  '<div class="row"><span>' + label + '</span><div class="track"><i class="' + style +
  '" style="width:' + (level / max * 100) + '%"></i></div><strong>' + pct(level) + '</strong></div>';

function recordings(clips) {
  let clip, speed = 1;
  const fps = 6; // validation/defense_20261202/build_videos.py
  function sync() {
    const index = Math.floor(video.currentTime * fps + 0.0001);
    const ended = index >= clip.mask.length;
    $('step').textContent = ended ? 'End of episode' : 'Decision ' + index;
    $('state').textContent = ended ? 'Last frames held' : clip.mask[index] === '0' ? 'Observation missing' : 'Observation delivered';
    [...$('trace').children].forEach((el, i) => el.classList.toggle('now', index === i));
  }
  function load() {
    const series = $('series').value, id = $('seed').value;
    clip = clips[series][id];
    video.pause();
    $('gap').disabled = true;
    video.src = clip.src;
    video.defaultPlaybackRate = video.playbackRate = speed;
    $('download').href = clip.src;
    $('clipLabel').textContent = series + ' · training seed ' + clip.seed + ' · L4 → L8';
    $('outcome').textContent = 'Grouped PER ' + clip.grouped.outcome + ' in ' + clip.grouped.length +
      ' steps · PER ' + clip.per.outcome + ' in ' + clip.per.length;
    $('trace').replaceChildren(...Array.from(clip.mask, (status, i) => {
      const segment = document.createElement('span');
      segment.className = status === '0' ? 'lost' : '';
      segment.title = 'Decision ' + i + (status === '0' ? ' · missing' : ' · delivered');
      return segment;
    }));
    sync();
  }
  video.onloadedmetadata = () => {
    $('gap').disabled = !clip.mask.includes('0');
    video.playbackRate = speed;
    sync();
  };
  video.ontimeupdate = video.onseeked = sync;
  if (video.requestVideoFrameCallback) {
    function tick() {
      sync();
      video.requestVideoFrameCallback(tick);
    }
    video.requestVideoFrameCallback(tick);
  }
  $('series').onchange = $('seed').onchange = load;
  $('gap').onclick = () => {
    video.pause();
    video.currentTime = (clip.mask.indexOf('0') + 0.5) / fps;
  };
  $('speed').onclick = () => {
    speed = speed === 1 ? 0.5 : 1;
    video.defaultPlaybackRate = video.playbackRate = speed;
    $('speed').setAttribute('aria-pressed', String(speed === 0.5));
  };
  load();
}

function evidence(data) {
  const names = {clean:'Clean observations', burst25_L8:'L8 bursts · 25%', burst25_L4:'L4 bursts · 25%'};
  function render() {
    const condition = $('condition').value, panel = $('panel').value;
    const values = data[panel + '/' + condition];
    const clean = data[panel + '/clean'];
    $('conditionNote').textContent = (condition.startsWith('early') ?
      'The gap starts at observation index 3 and stops at the episode boundary if it ends earlier.' :
      condition.startsWith('burst') ? '25% is the long-run observation loss rate. Short episodes may see fewer gaps.' :
      condition === 'clean' ? 'Every observation reaches the agent.' : 'Each update is dropped independently after reset.') +
      ' Each bar covers ' + values.Kaggle.n.toLocaleString('en-US') + ' episodes. The scale runs from 0 to 30%.';
    $('results').innerHTML = Object.entries(values).map(([series, d]) => {
      const [gap, low, high] = d.gap, [effect, lo, hi] = d.relative_robustness;
      return '<article><h3>' + series + '</h3>' +
        row('PER', 100 * d.per / d.n, 'per', 30) +
        row('Grouped PER', 100 * d.grouped / d.n, 'grouped', 30) +
        '<p><b>Δ ' + pp(gap) + ' pp</b> <span class="interval">95% interval [' + pp(low) + ', ' + pp(high) + ']</span></p>' +
        (condition === 'clean' ? '<p>Clean baseline for this evaluation set.</p>' :
         '<p>Clean Δ ' + pp(clean[series].gap[0]) + ' pp</p><p><b>Clean-adjusted ' + pp(effect) +
         ' pp</b><br><span class="interval">95% interval [' + pp(lo) + ', ' + pp(hi) + ']</span></p>') + '</article>';
    }).join('');
  }
  function populate() {
    const conditions = Object.keys(data).filter(k => k.startsWith($('panel').value + '/')).map(k => k.split('/')[1]);
    const old = $('condition').value;
    $('condition').replaceChildren(...conditions.map(c => new Option(names[c] ||
      (c.startsWith('early') ? 'Forced gap · ' + c.slice(5) + ' steps' : 'Independent · ' + c.slice(5) + '%'), c)));
    $('condition').value = conditions.includes(old) ? old : 'burst25_L8';
    render();
  }
  $('panel').onchange = populate;
  $('condition').onchange = render;
  populate();
}

const labels = ['Uniform','PER','Mixture','Grouped PER'];
function allocation() {
  const q = Number($('q').value) / 100, r = Number($('ratio').value);
  const per = q * r / (1 - q + q * r);
  return [q, per, (q + per) / 2, q];
}
function sampler() {
  $('qv').textContent = $('q').value + '%';
  $('rv').textContent = Number($('ratio').value).toFixed(2) + '×';
  $('bars').innerHTML = allocation().map((p, i) => row(labels[i], 100 * p, ['','per','','grouped'][i])).join('');
  $('draw').textContent = '';
}
$('sample').onclick = () => {
  $('draw').textContent = 'Tagged draws in 1,000 per method. ' + allocation().map((p,i) => {
    let count = 0;
    for (let j = 0; j < 1000; j++) count += Math.random() < p;
    return labels[i] + ' ' + count;
  }).join(' · ');
};
$('reset').onclick = () => { $('q').value = 40; $('ratio').value = 2.25; sampler(); };
$('q').oninput = $('ratio').oninput = sampler;
sampler();

let randomSeed = 17;
function channel() {
  const length = Number($('length').value);
  $('lv').textContent = length + (length === 1 ? ' step' : ' steps');
  let random = randomSeed, missing = false, previous = false, tags = 0, losses = 0;
  let cells = '';
  for (let i = 0; i < 60; i++) {
    losses += missing;
    if (i && (missing || previous)) tags++;
    cells += missing ? '<span class="lost">×</span>' : '<span></span>';
    previous = missing;
    random = (Math.imul(1664525, random) + 1013904223) >>> 0;
    missing = missing ? random / 2**32 >= 1 / length : random / 2**32 < 1 / (3 * length);
  }
  $('timeline').innerHTML = cells;
  $('count').textContent = losses + '/60 observations missing · ' + tags + '/59 transitions tagged';
  $('timeline').setAttribute('aria-label', $('count').textContent);
  document.querySelectorAll('[data-length]').forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.length === length)));
}
$('length').oninput = channel;
document.querySelectorAll('[data-length]').forEach(b => b.onclick = () => { $('length').value = b.dataset.length; channel(); });
$('resample').onclick = () => { randomSeed++; channel(); };
channel();

fetch('study-data.json').then(response => {
  if (!response.ok) throw Error(response.status);
  return response.json();
}).then(data => {
  recordings(data.clips);
  evidence(data.results);
}).catch(error => {
  $('error').hidden = false;
  $('error').textContent = 'Episode data could not load. Reload the hosted demo or serve docs over HTTP.';
  console.error(error);
});
