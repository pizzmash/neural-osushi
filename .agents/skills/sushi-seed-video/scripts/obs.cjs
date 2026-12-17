// OBS WebSocket v5 client for our isolated portable instance. Requires Node 22+.
const {createHash, randomUUID} = require('node:crypto');
const {readFileSync} = require('node:fs');
const [config, command] = process.argv.slice(2);
const {port, password} = JSON.parse(readFileSync(config, 'utf8'));
const ws = new WebSocket('ws://127.0.0.1:' + port);
const pending = new Map();
const timer = setTimeout(() => fail('OBS timed out'), 15000);
function fail(message) { console.error(message); process.exit(1); }
function hash(s) { return createHash('sha256').update(s).digest('base64'); }
function call(requestType, requestData = {}) {
  const requestId = randomUUID();
  return new Promise((resolve, reject) => {
    pending.set(requestId, {resolve, reject});
    ws.send(JSON.stringify({op: 6, d: {requestId, requestType, requestData}}));
  });
}
async function control() {
  if (command === 'setup') {
    const {inputs} = await call('GetInputList');
    if (inputs.length) throw Error('Expected an empty private OBS scene');
    const window = 'Make_it_Sushi:UnityWndClass:Make_it_Sushi.exe';
    for (const [inputName, inputKind, settings] of [
      ['Game video', 'window_capture', {method: 2, client_area: true, cursor: false}],
      ['Game audio', 'wasapi_process_output_capture', {}],
    ]) {
      await call('CreateInput', {sceneName: 'Game', inputName, inputKind,
        inputSettings: {window, priority: 0, ...settings}, sceneItemEnabled: true});
    }
    return call('GetVideoSettings');
  }
  if (command === 'ready') return call('GetVersion');
  if (command === 'start') return call('StartRecord');
  if (command === 'stop') return call('StopRecord');
  if (command === 'status') {
    const {sceneItemId} = await call('GetSceneItemId', {sceneName:'Game',sourceName:'Game video'});
    const {sceneItemTransform} = await call('GetSceneItemTransform', {sceneName:'Game',sceneItemId});
    return {record: await call('GetRecordStatus'), width: sceneItemTransform.sourceWidth,
            height: sceneItemTransform.sourceHeight};
  }
  throw Error('Unknown OBS command');
}
ws.onerror = () => fail('Private OBS WebSocket unavailable');
ws.onmessage = async ({data}) => {
  try {
    const {op,d} = JSON.parse(data);
    if (op === 0) {
      const {salt,challenge} = d.authentication;
      ws.send(JSON.stringify({op:1,d:{rpcVersion:1,eventSubscriptions:0,
        authentication:hash(hash(password + salt) + challenge)}}));
    } else if (op === 2) {
      console.log(JSON.stringify(await control() || {}));
      clearTimeout(timer); ws.close();
    } else if (op === 7) {
      const cb = pending.get(d.requestId);
      if (!cb) return;
      pending.delete(d.requestId);
      if (d.requestStatus.result) cb.resolve(d.responseData || {});
      else cb.reject(Error(d.requestType + ': ' + JSON.stringify(d.requestStatus)));
    }
  } catch (err) { fail(String(err)); }
};
