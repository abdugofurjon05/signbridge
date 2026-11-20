// Runs in the PAGE (MAIN world) of Meet/Zoom before their code.
// Wraps getUserMedia so the camera video the meeting sends to other people has the
// deaf user's sign captions drawn on it -> the hearing person needs NO extension.
(() => {
  if (window.__signbridgeInjected) return;
  window.__signbridgeInjected = true;

  const state = { enabled: true, text: '', final: false, ts: 0, holdMs: 7000 };

  window.addEventListener('message', (e) => {
    if (e.source !== window) return;
    const d = e.data;
    if (!d || d.__signbridge !== true) return;
    if (d.type === 'SIGN_CAPTION') Object.assign(state, { text: d.text || '', final: !!d.final, ts: performance.now() });
    if (d.type === 'SETTINGS') state.enabled = !!d.burnIn;
    if (d.type === 'CLEAR') state.text = '';
  });

  const md = navigator.mediaDevices;
  if (!md || !md.getUserMedia) return;
  if (typeof MediaStreamTrackProcessor === 'undefined' || typeof MediaStreamTrackGenerator === 'undefined') return;

  const original = md.getUserMedia.bind(md);
  md.getUserMedia = async function (constraints) {
    const stream = await original(constraints);
    if (!constraints || !constraints.video) return stream;
    try { return wrap(stream); } catch (e) { console.warn('[SignBridge] could not wrap camera', e); return stream; }
  };

  function wrapLines(ctx, text, maxWidth) {
    const words = text.split(/\s+/);
    const lines = [];
    let line = '';
    for (const w of words) {
      const test = line ? `${line} ${w}` : w;
      if (ctx.measureText(test).width > maxWidth && line) { lines.push(line); line = w; } else line = test;
    }
    if (line) lines.push(line);
    return lines.slice(-2); // last two lines
  }

  function drawCaption(ctx, w, h) {
    const size = Math.max(16, Math.round(h * 0.055));
    ctx.font = `600 ${size}px system-ui, sans-serif`;
    const lines = wrapLines(ctx, state.text, w * 0.86);
    const lh = size * 1.3;
    const boxH = lines.length * lh + size * 0.6;
    const boxW = Math.min(w * 0.92, Math.max(...lines.map((l) => ctx.measureText(l).width)) + size * 1.2);
    const x = (w - boxW) / 2;
    const y = h - boxH - h * 0.05;
    ctx.fillStyle = 'rgba(0,0,0,0.72)';
    if (ctx.roundRect) { ctx.beginPath(); ctx.roundRect(x, y, boxW, boxH, size * 0.4); ctx.fill(); } else ctx.fillRect(x, y, boxW, boxH);
    ctx.fillStyle = state.final ? '#ffffff' : '#d0d0d0';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    lines.forEach((l, i) => ctx.fillText(l, w / 2, y + size * 0.3 + i * lh));
  }

  function wrap(stream) {
    const [vt] = stream.getVideoTracks();
    if (!vt) return stream;
    const processor = new MediaStreamTrackProcessor({ track: vt });
    const generator = new MediaStreamTrackGenerator({ kind: 'video' });
    let canvas = null, ctx = null;

    const transformer = new TransformStream({
      transform(frame, controller) {
        const show = state.enabled && state.text && performance.now() - state.ts < state.holdMs;
        if (!show) { controller.enqueue(frame); return; }
        const w = frame.displayWidth, h = frame.displayHeight;
        if (!canvas || canvas.width !== w || canvas.height !== h) {
          canvas = new OffscreenCanvas(w, h);
          ctx = canvas.getContext('2d');
        }
        ctx.drawImage(frame, 0, 0, w, h);
        drawCaption(ctx, w, h);
        const init = { timestamp: frame.timestamp };
        if (frame.duration != null) init.duration = frame.duration;
        const out = new VideoFrame(canvas, init);
        frame.close();
        controller.enqueue(out);
      },
    });
    processor.readable.pipeThrough(transformer).pipeTo(generator.writable).catch(() => {});

    // Make the generated track behave like the real camera track for the meeting app.
    const stopGen = generator.stop.bind(generator);
    generator.stop = () => { stopGen(); vt.stop(); };
    generator.getSettings = () => vt.getSettings();
    generator.getCapabilities = () => (vt.getCapabilities ? vt.getCapabilities() : {});
    generator.getConstraints = () => vt.getConstraints();
    generator.applyConstraints = (c) => vt.applyConstraints(c);
    try { Object.defineProperty(generator, 'label', { get: () => vt.label }); } catch { /* ignore */ }
    vt.addEventListener('ended', () => stopGen());

    return new MediaStream([generator, ...stream.getAudioTracks()]);
  }
})();
