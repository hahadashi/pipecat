// Copyright (c) 2026, Daily
// SPDX-License-Identifier: BSD 2-Clause License

// Offline browser regression. No service, credentials or microphone required.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {test} = require("node:test");
const {chromium} = require("playwright-core");

async function openStudio(t) {
  const browser = await chromium.launch({channel: "chrome"});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport: {width: 1280, height: 800}});
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  t.after(() => assert.deepEqual(errors, []));
  await page.route("**/*", route => route.abort());
  return page;
}

const studioHtml = readFileSync(join(__dirname, "../examples/voice/volcengine-studio.html"), "utf8");

test("Voice Studio renders call-local snapshots independently of the transcript", async t => {
  const page = await openStudio(t);
  await page.clock.install({time:new Date("2026-01-01T00:00:00Z")});
  await page.clock.pauseAt(new Date("2026-01-01T00:01:00Z"));
  await page.setContent(studioHtml);
  const send = (type, data) => page.evaluate(message => receive(message), {type, data});
  const update = state => send("server-message", {type:"voice-investigation-state", ...state});
  const tool = (id, request) => send("llm-function-call-in-progress", {
    function_name:"delegate", tool_call_id:id, arguments:{request},
  });
  const accept = (id, version) => send("llm-function-call-stopped", {
    tool_call_id:id, result:{status:"delegated", version},
  });
  const rows = page.locator(".task");
  const text = selector => page.locator(selector).innerText();
  await update({enabled:false});
  assert.match(await text("#taskList"), /未启用/);
  await update({limits:{running:1, waiting:0, playing:1, reserved:null}});
  assert.match(await text("#counts"), /未启用/);
  assert.doesNotMatch(await text("#capacity"), /汇报预留/);
  await tool("a", "北京展览");
  await tool("b", "<img src=x onerror=alert(1)>");
  await accept("b", 2);
  const five = {
    limits:{running:2, waiting:3, playing:1, reserved:4}, reserved:2, version:5,
    running:["T1","T2"], waiting:["T3","T4","T5"],
    tasks:Array.from({length:5}, (_, i) => ({
      label:"T" + (i+1), task_type:"web_research", elapsed_ms:12000,
    })),
  };
  await update(five);
  await accept("a", 1);
  assert.equal(await rows.count(), 5);
  assert.equal(await rows.first().locator(".task-topic").innerText(), "北京展览");
  assert.equal(await rows.nth(1).locator("img").count(), 0);
  assert.match(await rows.nth(1).innerText(), /<img/);
  assert.match(await rows.last().innerText(), /队列第 3 位/);
  assert.deepEqual(await page.locator("#counts b").allTextContents(), ["2/ 2", "3/ 3", "0", "0/ 1"]);
  assert.ok(await page.locator("#taskList").evaluate(el => el.clientHeight >= el.scrollHeight));
  await page.clock.fastForward(2200);
  assert.match(await rows.first().innerText(), /00:14/);
  await page.click("#clear");
  assert.equal(await rows.count(), 5);
  await update({...five, running:["T2","T3"], waiting:["T4","T5"], playing:["T1"],
    tasks:five.tasks.map(task => task.label === "T3" ?
      {...task, queue_ms:8000, tools:["brave_web_search"]} : task)});
  assert.match(await rows.nth(2).innerText(), /brave_web_search.*曾排队 00:08.*执行中/s);
  assert.match(await rows.nth(3).innerText(), /队列第 1 位/);
  await update({...five, running:[], waiting:["T5"], pending:["T1","T2","T3"], paused:["T4"],
    reserved:4, report_limited:true});
  assert.match(await text("#capacity"), /4 \/ 4.*暂停待重播.*等待开播/s);
  assert.match(await rows.nth(3).innerText(), /暂停待重播/);
  for (const width of [320, 390, 820, 1280]) {
    await page.setViewportSize({width, height:800});
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  }
  await update({running:["T1"], playing:["T1"], stopping:1});
  assert.equal(await rows.count(), 1);
  assert.match(await rows.first().innerText(), /执行中.*播报中/s);
  assert.match(await text("#capacity"), /清理中/);
  await update({version:5, history:[{label:"T1", outcome:"ended", elapsed_ms:64200}]});
  await page.click("#historyView");
  await page.clock.fastForward(5000);
  assert.match(await rows.first().innerText(), /北京展览.*已播完.*01:04/s);
  await page.evaluate(() => {session = {abort:new AbortController()}; end(session);});
  assert.equal(await rows.count(), 0);
  assert.equal(await text("#historyView"), "历史 0");
  await update({running:["T1"]});
  assert.doesNotMatch(await rows.first().innerText(), /北京展览/);
});

test("Long transcripts scroll inside the panel and preserve the reader's position", async t => {
  const page = await openStudio(t);
  await page.setContent(studioHtml);
  const log = page.locator("#messages");
  const latest = page.locator("#latest");
  const layout = () => page.evaluate(() => [
    document.documentElement.scrollHeight, document.querySelector(".call").clientHeight,
    document.querySelector("#investigations").clientHeight, document.querySelector("#messages").clientHeight,
  ]);
  const atBottom = () => log.evaluate(el => Math.abs(el.scrollHeight - el.scrollTop - el.clientHeight) <= 2);
  const more = () => page.evaluate(() => {
    receive({type:"bot-output", data:{text:"再补充一条结果。".repeat(30), spoken_status:"new"}});
  });
  for (const [width, height] of [[1280,800], [1440,960], [820,800], [390,844], [320,680]]) {
    await page.setViewportSize({width, height});
    const initial = await layout();
    await page.evaluate(() => {
      receive({type:"user-input", data:{text:"分别调查五个城市的展览。", final:true}});
      for (let i=1; i<=5; i++) {
        const data = {tool_call_id:"d"+i, function_name:"delegate", arguments:{request:"展览".repeat(100)}};
        receive({type:"llm-function-call-in-progress", data});
        receive({type:"llm-function-call-stopped", data:{...data, result:{status:"delegated", version:i}}});
        receive({type:"bot-output", data:{text:"这里是本次展览的详细情况。".repeat(24),
          output_type:"investigation-report", spoken_status:"new"}});
      }
    });
    assert.deepEqual(await layout(), initial);
    assert.ok(await log.evaluate(el => el.scrollHeight > el.clientHeight && el.scrollTop > 0));
    assert.ok(await atBottom());
    // Expand the tool at the visible bottom. Unfolding a row above the viewport
    // can keep the reader at the bottom via Chrome's own scroll anchoring.
    await page.evaluate(() => receive({type:"llm-function-call-in-progress", data:{
      tool_call_id:"last", function_name:"brave_web_search", arguments:{query:"展览".repeat(300)},
    }}));
    await log.locator("summary").last().click();
    await latest.waitFor({state:"visible", timeout:2000});
    await latest.click();
    await log.evaluate(el => el.scrollTop = 50);
    await latest.waitFor({state:"visible", timeout:2000});
    const position = await log.evaluate(el => el.scrollTop);
    await more();
    assert.equal(await log.evaluate(el => el.scrollTop), position);
    assert.deepEqual(await layout(), initial);
    await latest.click();
    await more();
    assert.ok(await atBottom());
    assert.ok(await latest.isHidden());
    await log.evaluate(el => el.scrollTop = 0);
    await latest.waitFor({state:"visible", timeout:2000});
    await log.evaluate(el => el.scrollTop = el.scrollHeight);
    await more();
    assert.ok(await atBottom());
    await page.click("#clear");
    assert.ok(await latest.isHidden());
    assert.deepEqual(await layout(), initial);
  }
});
