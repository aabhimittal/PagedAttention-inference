// The interactive visualizer, served as a single self-contained HTML string.
export const INDEX_HTML = /* html */ `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PagedAttention · serving playground</title>
<style>
  :root {
    --bg0:#0b0f17; --bg1:#111827; --bg2:#1b2536; --line:#25324a;
    --txt:#e6edf6; --mut:#8ba0bd; --acc:#5eead4; --acc2:#818cf8; --warn:#fbbf24; --bad:#fb7185;
    --free:#182234;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg0);color:var(--txt);font:14px/1.5 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
  header{padding:22px 24px 8px}
  h1{margin:0;font-size:20px;letter-spacing:.2px}
  h1 span{color:var(--acc)}
  .sub{color:var(--mut);font-size:13px;margin-top:4px;max-width:820px}
  .wrap{padding:12px 24px 48px;display:grid;gap:16px;grid-template-columns:1fr;max-width:1120px}
  .card{background:linear-gradient(180deg,var(--bg1),var(--bg0));border:1px solid var(--line);border-radius:14px;padding:16px}
  .card h2{margin:0 0 10px;font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:var(--mut)}
  .controls{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end}
  .ctrl{display:flex;flex-direction:column;gap:4px}
  .ctrl label{font-size:11px;color:var(--mut)}
  .ctrl input{width:96px;background:var(--bg2);border:1px solid var(--line);color:var(--txt);border-radius:8px;padding:7px 9px;font-size:13px}
  button{background:var(--acc);color:#04211c;border:0;border-radius:9px;padding:9px 16px;font-weight:600;cursor:pointer;font-size:13px}
  button.ghost{background:var(--bg2);color:var(--txt);border:1px solid var(--line)}
  button:disabled{opacity:.5;cursor:default}
  .stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:4px}
  .stat{background:var(--bg2);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
  .stat .k{color:var(--mut);font-size:11px}
  .stat .v{font-size:20px;font-weight:700;margin-top:2px}
  .stat .v.acc{color:var(--acc)} .stat .v.acc2{color:var(--acc2)} .stat .v.warn{color:var(--warn)}
  #grid{width:100%;height:auto;image-rendering:pixelated;border-radius:8px;background:var(--free)}
  .legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--mut);font-size:12px;margin-top:8px}
  .legend b{display:inline-block;width:11px;height:11px;border-radius:3px;vertical-align:-1px;margin-right:5px}
  .timeline{display:flex;align-items:center;gap:12px;margin-top:10px}
  .timeline input[type=range]{flex:1}
  .phase{font-size:12px;padding:2px 8px;border-radius:999px;border:1px solid var(--line)}
  .phase.prefill{color:var(--acc2)} .phase.decode{color:var(--acc)} .phase.idle{color:var(--mut)}
  .bars{display:flex;gap:2px;align-items:flex-end;height:80px;margin-top:6px}
  .bars .b{flex:1;background:var(--acc);opacity:.55;border-radius:2px 2px 0 0;min-height:1px}
  .bars .b.pre{background:var(--bad);opacity:.9}
  textarea{width:100%;min-height:70px;background:var(--bg2);border:1px solid var(--line);color:var(--txt);border-radius:8px;padding:10px;font-size:13px;resize:vertical}
  .gen-out{white-space:pre-wrap;background:var(--bg2);border:1px solid var(--line);border-radius:8px;padding:12px;margin-top:10px;min-height:48px;color:var(--txt)}
  .row{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
  .pill{font-size:11px;color:var(--mut);border:1px solid var(--line);border-radius:999px;padding:3px 9px}
  .ok{color:var(--acc)} .err{color:var(--bad)}
  a{color:var(--acc2)}
  code{background:var(--bg2);padding:1px 5px;border-radius:5px;font-size:12px}
  @media (min-width:900px){ .two{grid-template-columns:3fr 2fr} }
</style>
</head>
<body>
<header>
  <h1><span>Paged</span>Attention · serving playground</h1>
  <div class="sub">
    An interactive, edge-hosted view of the vLLM-style KV-cache machinery: a paged, reference-counted
    cache with copy-on-write, driven by a continuous-batching scheduler that preempts under memory pressure.
    The simulation and the attention-correctness check run in TypeScript inside a Cloudflare Worker;
    the generator calls <b>Workers AI</b> (Cloudflare's free GPU tier) for real tokens.
  </div>
</header>

<div class="wrap">
  <div class="card">
    <h2>Continuous-batching simulation</h2>
    <div class="controls">
      <div class="ctrl"><label>requests</label><input id="numRequests" type="number" value="48" min="1" max="400"></div>
      <div class="ctrl"><label>GPU blocks</label><input id="gpuBlocks" type="number" value="96" min="8" max="512"></div>
      <div class="ctrl"><label>block size</label><input id="blockSize" type="number" value="8" min="1" max="64"></div>
      <div class="ctrl"><label>max context</label><input id="maxContext" type="number" value="256" min="16" max="2048"></div>
      <div class="ctrl"><label>seed</label><input id="seed" type="number" value="0" min="0"></div>
      <button id="run">Run simulation</button>
      <button id="play" class="ghost" disabled>▶ Play</button>
    </div>

    <div class="stats" id="stats"></div>

    <div class="timeline">
      <span class="phase idle" id="phase">idle</span>
      <input id="scrub" type="range" min="0" max="0" value="0" disabled>
      <span class="pill" id="stepLabel">step –</span>
    </div>

    <div style="margin-top:12px">
      <canvas id="grid" width="640" height="200"></canvas>
      <div class="legend">
        <span><b style="background:var(--free)"></b> free block</span>
        <span><b style="background:var(--acc)"></b> in use (colored per request)</span>
        <span>Each cell = one physical KV block (<span id="bsLbl">8</span> token slots).</span>
      </div>
    </div>

    <div style="margin-top:14px">
      <div class="row" style="justify-content:space-between">
        <span class="pill">cache occupancy over time · <span class="err">red = preemption</span></span>
      </div>
      <div class="bars" id="bars"></div>
    </div>
  </div>

  <div class="card">
    <h2>Attention kernel correctness (edge)</h2>
    <div class="row">
      <button id="verify" class="ghost">Run paged = dense check</button>
      <span id="verifyOut" class="pill">not run</span>
    </div>
    <div class="sub" style="margin-top:8px">
      Gathers K/V from a deliberately shuffled, non-contiguous block table and compares causal attention
      against the contiguous (dense) computation. Max absolute difference should be ~0 (floating-point noise).
    </div>
  </div>

  <div class="card">
    <h2>Real generation · Workers AI (free GPU)</h2>
    <div class="sub" style="margin-bottom:10px">
      This calls a real GPU-backed model on Cloudflare's edge (<code id="modelLbl">@cf/meta/llama-3.1-8b-instruct</code>).
      PagedAttention is the KV-cache technique that makes serving like this memory-efficient — the panels above
      visualize that technique; this panel shows the real inference it powers. Free tier: 10,000 neurons/day.
    </div>
    <textarea id="prompt">In two sentences, explain why PagedAttention improves LLM serving throughput.</textarea>
    <div class="row" style="margin-top:10px">
      <button id="gen">Generate</button>
      <span id="genMeta" class="pill">idle</span>
    </div>
    <div class="gen-out" id="genOut">—</div>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
let sim = null, frame = 0, timer = null;
const palette = ['#5eead4','#818cf8','#fbbf24','#fb7185','#34d399','#f472b6','#60a5fa','#a3e635','#f59e0b','#c084fc','#22d3ee','#fca5a5'];

async function runSim() {
  $('run').disabled = true; $('run').textContent = 'Running…';
  const cfg = {
    numRequests:+$('numRequests').value, gpuBlocks:+$('gpuBlocks').value,
    blockSize:+$('blockSize').value, maxContext:+$('maxContext').value, seed:+$('seed').value,
  };
  try {
    const r = await fetch('/api/simulate', {method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(cfg)});
    sim = await r.json();
  } finally {
    $('run').disabled = false; $('run').textContent = 'Run simulation';
  }
  if (sim.error) { alert(sim.error); return; }
  $('bsLbl').textContent = sim.summary.blockSize;
  renderSummary(sim.summary);
  renderBars(sim.steps);
  $('scrub').max = sim.steps.length - 1; $('scrub').value = 0; $('scrub').disabled = false;
  $('play').disabled = false;
  frame = 0; draw(0);
}

function renderSummary(s) {
  const util = (s.peakUtilization*100).toFixed(1);
  $('stats').innerHTML = [
    ['requests served', s.numRequests, ''],
    ['scheduler steps', s.totalSteps, ''],
    ['preemptions', s.totalPreemptions, s.totalPreemptions>0?'warn':''],
    ['peak paged KV', s.peakPagedSlots.toLocaleString()+' slots', 'acc'],
    ['naive reservation', s.peakNaiveSlots.toLocaleString()+' slots', ''],
    ['memory efficiency', s.memorySavings.toFixed(1)+'×', 'acc2'],
    ['peak utilization', util+'%', ''],
  ].map(([k,v,c])=>'<div class="stat"><div class="k">'+k+'</div><div class="v '+c+'">'+v+'</div></div>').join('');
}

function renderBars(steps) {
  const N = steps.length, maxBars = 160;
  const stride = Math.max(1, Math.ceil(N/maxBars));
  let html = '';
  for (let i=0;i<N;i+=stride){
    const st = steps[i];
    const h = Math.round(st.occupancy*100);
    const cls = st.preemptedThisStep>0 ? 'b pre' : 'b';
    html += '<div class="'+cls+'" style="height:'+h+'%" title="step '+st.t+' · '+h+'% · '+st.running+' running"></div>';
  }
  $('bars').innerHTML = html;
}

function draw(i) {
  if (!sim) return;
  const st = sim.steps[i];
  const owners = st.owners, n = owners.length;
  const cols = Math.ceil(Math.sqrt(n*2.2)), rows = Math.ceil(n/cols);
  const cv = $('grid'), ctx = cv.getContext('2d');
  const W = cv.width, H = W * rows/cols;
  cv.height = H;
  const cw = W/cols, ch = H/rows, pad = Math.max(1, cw*0.08);
  ctx.clearRect(0,0,W,H);
  for (let b=0;b<n;b++){
    const x=(b%cols)*cw, y=Math.floor(b/cols)*ch;
    const owner = owners[b];
    ctx.fillStyle = owner<0 ? '#182234' : palette[owner % palette.length];
    if (owner<0) ctx.globalAlpha=1; else ctx.globalAlpha=0.92;
    roundRect(ctx, x+pad, y+pad, cw-2*pad, ch-2*pad, Math.min(4,cw*0.12));
    ctx.fill();
  }
  ctx.globalAlpha=1;
  $('phase').className = 'phase '+st.phase; $('phase').textContent = st.phase;
  $('stepLabel').textContent = 'step '+st.t+' · '+st.running+' running · '+st.waiting+' waiting · '+(st.occupancy*100).toFixed(0)+'% full';
  $('scrub').value = i;
}
function roundRect(ctx,x,y,w,h,r){ctx.beginPath();ctx.moveTo(x+r,y);ctx.arcTo(x+w,y,x+w,y+h,r);ctx.arcTo(x+w,y+h,x,y+h,r);ctx.arcTo(x,y+h,x,y,r);ctx.arcTo(x,y,x+w,y,r);ctx.closePath();}

function play() {
  if (timer){ clearInterval(timer); timer=null; $('play').textContent='▶ Play'; return; }
  $('play').textContent='⏸ Pause';
  timer = setInterval(()=>{
    frame++;
    if (frame>=sim.steps.length){ frame=0; }
    draw(frame);
  }, 90);
}

$('run').onclick = runSim;
$('play').onclick = play;
$('scrub').oninput = (e)=>{ frame=+e.target.value; draw(frame); if(timer){clearInterval(timer);timer=null;$('play').textContent='▶ Play';} };

$('verify').onclick = async () => {
  $('verifyOut').textContent='running…';
  const r = await fetch('/api/verify'); const d = await r.json();
  const ok = d.maxAbsDiff < 1e-6;
  $('verifyOut').className = 'pill '+(ok?'ok':'err');
  $('verifyOut').textContent = (ok?'✓ match':'✗ diverged')+' · maxAbsDiff='+d.maxAbsDiff.toExponential(2)+' ('+d.tokens+' tokens, block '+d.blockSize+')';
};

$('gen').onclick = async () => {
  $('gen').disabled = true; $('genMeta').textContent='generating on GPU…'; $('genOut').textContent='…';
  try {
    const r = await fetch('/api/generate', {method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({prompt:$('prompt').value})});
    const d = await r.json();
    if (d.error){ $('genMeta').className='pill err'; $('genMeta').textContent='error'; $('genOut').textContent=d.error; }
    else { $('genMeta').className='pill ok'; $('genMeta').textContent=d.model+' · '+d.latency_ms+' ms'; $('genOut').textContent=d.response; }
  } catch(e){ $('genOut').textContent=String(e); }
  finally { $('gen').disabled=false; }
};

runSim();
</script>
</body>
</html>`;
