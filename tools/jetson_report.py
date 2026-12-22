"""Produce a shareable, offline comparison from aggregate Jetson timing evidence."""

import argparse
import json
from pathlib import Path


def build(data):
    end = data["localhost_nt4"]["final_installed"]
    camera = end["vision"]["latency_ms"]
    motion = end["wm"]["processing"]
    network = data["java_simulation"]
    desktop = data["processing_only"]
    stats = {
        "fps": end["vision_fps"],
        "watts": end["tegrastats"]["mean_input_w"],
        "temperature": end["tegrastats"]["peak_junction_c"],
        "skips": end["reader_skips"],
        "rows": [
            ["Vision GPU step", end["vision"]["gpu_step_ms"]],
            ["Camera read to result", camera],
            ["Two motion predictions", end["wm"]["model"]],
            ["Motion with traffic", motion],
            [
                "Standard send",
                network["wpilib2026_wifi_ssh"]["ms"]["accepted_to_result"],
            ],
            [
                "Background send",
                network["wpilib2026_wifi_ssh_flush"]["ms"]["accepted_to_result"],
            ],
            ["Sequential CPU", desktop["onnx_sequential"]["wm_step_ms"]],
            ["Batched CPU", desktop["onnx_batched"]["wm_step_ms"]],
            ["Batched CPU, cores 4–5", desktop["onnx_cpu45_768"]["wm_step_ms"]],
            ["CUDA graph", desktop["cuda_graph"]["wm_step_ms"]],
        ],
    }
    # No scripts, paths, frame data or other strings from input may enter the HTML.
    for _, obj in stats["rows"]:
        if (
            len(obj["p50_p95_p99_max"]) != 4
            or not 0 <= obj["at_least_15ms"] <= obj["count"]
        ):
            raise ValueError("Invalid timing summary")
    return PAGE.replace(
        "__STATS__", json.dumps(stats, allow_nan=False).replace("<", r"\u003c")
    )


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>1086 · Vision and motion on the Jetson</title>
<style>
:root{background:#f7f7f2;color:#102e37;font:16px/1.5 system-ui,sans-serif;--line:#c3cec8;--ink:#102e37;--teal:#08735f;--warm:#a44417}
*{box-sizing:border-box}
body{margin:0 auto;padding:32px 5vw 48px;max-width:1120px}
header,.toolbar,footer,nav{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
header,footer,nav{border-top:1px solid var(--line);padding:13px 0}
header{font:600 .85rem ui-monospace,monospace;letter-spacing:.07em;border-top:3px solid var(--ink)}
h1{font-size:clamp(2rem,4.5vw,3.65rem);letter-spacing:-.045em;line-height:1.08;margin:24px 0 14px}
p{max-width:77ch;color:#40585d;margin:8px 0 20px}
button{font:inherit;cursor:pointer;color:inherit;border:1px solid var(--line);background:transparent;padding:9px 16px}
button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:white}
button:focus-visible{outline:3px solid #d39133;outline-offset:2px}
.buttons{display:flex;gap:4px;flex-wrap:wrap}
.toolbar{margin:24px 0 8px}
h2{font-size:1.22rem;margin:0;letter-spacing:-.015em}
h3{font-size:1.03rem;margin:20px 0 6px}
.bar,.scale{display:grid;grid-template-columns:minmax(182px,23%) 1fr 100px;align-items:center;gap:10px}
.bar{padding:12px 0;border-top:1px solid var(--line)}
.bar b{font-weight:560}
.bar small{display:block;color:#4f6265;font-size:.79rem}
.track{height:16px;background:#dfe5e1;position:relative}
.tick{position:absolute;top:-8px;height:32px;border-left:2px solid #963d19;z-index:1}
.fill{height:100%;background:var(--teal);transition:width .17s}
.slow .fill{background:var(--warm)}
.slow output{color:var(--warm)}
.scale{padding:8px 0 14px;font:.76rem ui-monospace,monospace;color:#415963}
.ruler{display:flex;position:relative;justify-content:space-between}
.ruler b{position:absolute;transform:translateX(-50%);white-space:nowrap;color:#963d19}
output{font:600 1.01rem ui-monospace,monospace;text-align:right}
nav{gap:5px;line-height:1.15}
nav strong{color:var(--teal);font-size:1.4rem}
nav span{display:block;color:#415963;font-size:.78rem;margin-top:6px}
section{padding:4px 0 9px}
footer{color:#435457;font-size:.82rem}
a{color:var(--teal)}
@media(max-width:670px){
body{padding:22px 5vw}nav div{width:47%;padding:6px 0}
.bar,.scale{grid-template-columns:1fr 85px;gap:5px}
.bar .track{grid-column:1/3;grid-row:2;height:11px;margin-top:6px}
.tick{top:-5px;height:21px}
.ruler{grid-column:1/3}
button{padding:8px 10px;font-size:.91rem}
.scale span:empty{display:none}header span+span{font-size:.75rem}output{font-size:.90rem}}
@media(prefers-reduced-motion:reduce){.fill{transition:none}}
@media print{body{padding:12px 20px;font-size:12px}h1{font-size:27px}nav strong{font-size:18px}section{break-inside:avoid}*{print-color-adjust:exact}.bar{padding:8px 0}.toolbar{margin:8px 0}.buttons button[aria-pressed=false]{display:none}p{margin:6px 0}}
</style>
<header><span>1086 &nbsp; / &nbsp; ROBOTICS</span><span>JETSON ORIN NANO SUPER &nbsp; · &nbsp; BENCH TEST</span></header>
<h1>Can both models run in 15 ms?</h1>
<p>A real webcam looked for FUEL and robots while a motion model predicted two ways the swerve base could move. The test used simulated drive commands and stereo observations. Both processes ran on the same board.</p>
<nav id="summary" aria-label="Ten-minute test"></nav>
<div class="toolbar"><h2>Processing time in milliseconds</h2>
<div class="buttons" role="group" aria-label="Timing statistic">
<button aria-pressed="false">Median</button><button aria-pressed="true">p95</button>
<button aria-pressed="false">p99</button><button aria-pressed="false">Maximum</button></div></div>
<p id="description" aria-live="polite"></p>
<section><h3>01 &nbsp; Running together &nbsp;·&nbsp; 10 minutes</h3>
<div id="live"></div>
<p>The camera clock starts when the host has read the image. Motion timing includes two 160 ms predictions and, in the full update, opponent tracking. Each pair overlaps. Read the times separately.</p></section>
<section><h3>02 &nbsp; From a Java request to a forecast &nbsp;·&nbsp; Wi-Fi</h3>
<div id="wireless"></div>
<p>Two 60-second trials used a Mac, SSH forwarding and the real Kitbot publisher. This includes delivery time. No robot was connected. Processor settings also changed between trials.</p></section>
<section><h3>03 &nbsp; Motion code comparison &nbsp;·&nbsp; Local input</h3>
<div id="trial"></div>
<p>In these shorter trials the Brio ran alongside the predictor. The custom CUDA kernels computed all three ensemble members in FP32. The largest difference from the reference was 0.000002265 in normalized units across 147,456 checked outputs.</p></section>
<footer><span>Read-only testing. Field accuracy and the robot network still need testing.</span>
<a href="https://github.com/Antigro09/FRC-World-Model/blob/main/docs/JETSON_RESULTS.md">Methods and all trials</a></footer>
<script>
const d=__STATS__, by=id=>document.getElementById(id)
const fmt=n=>n.toLocaleString('en-US')
const splits=[[0,4,'live'],[4,6,'wireless'],[6,10,'trial']]
const desc=['Half the samples finished within the time shown.','95% of samples finished within the time shown.','99% of samples finished within the time shown.','These are the longest times recorded.']
const newEl=(node,type,cls='',value='')=>{const e=document.createElement(type);e.className=cls;e.textContent=value;node.append(e);return e}
for(const [v,l] of [[d.fps.toFixed(2),'Frames per second'],[fmt(d.rows[1][1].count),'Processed frames'],[fmt(d.rows[3][1].count),'Motion updates'],[d.watts.toFixed(2)+' W','Mean board input'],[d.temperature.toFixed(1)+' °C','Peak junction']]){
const q=newEl(by('summary'),'div');newEl(q,'strong','',v);newEl(q,'span','',l)}
const buttons=[...document.querySelectorAll('button')]
function render(i){
buttons.forEach((b,j)=>b.setAttribute('aria-pressed',i===j?'true':'false'))
by('description').textContent=desc[i]+' The marker is the 15 ms target. Counts below each label include all measured samples at or above 15 ms.'
const limit=Math.max(25,Math.ceil(Math.max(...d.rows.map(row=>row[1].p50_p95_p99_max[i]))/5)*5)
for(const [from,to,id] of splits){
const root=by(id);root.replaceChildren()
const axis=newEl(root,'div','scale');newEl(axis,'span')
const rule=newEl(axis,'div','ruler');newEl(rule,'span','','0');newEl(rule,'b','','15 ms').style.left=(1500/limit)+'%';newEl(rule,'span','',String(limit))
for(const [name,a] of d.rows.slice(from,to)){
const n=a.p50_p95_p99_max[i],line=newEl(root,'div','bar'+(n>=15?' slow':''))
const label=newEl(line,'div');newEl(label,'b','',name);newEl(label,'small','',fmt(a.at_least_15ms)+' of '+fmt(a.count)+' ≥ 15 ms')
const track=newEl(line,'div','track');newEl(track,'div','tick').style.left=(1500/limit)+'%'
newEl(track,'div','fill').style.width=(100*n/limit)+'%';newEl(line,'output','',n.toFixed(2)+' ms')
}
}}
buttons.forEach((b,i)=>b.onclick=()=>render(i));render(1)
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path, default=Path("docs/jetson-results.json"))
    options = parser.parse_args()
    options.output.write_text(build(json.loads(options.input.read_text())))
