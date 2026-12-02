// Agent audio playback: a queue of Float32 chunks at the server's rate, resampled linearly to
// the context's rate. Messages in: {type:"format", sampleRate}, {type:"audio", samples},
// {type:"flush"}. Messages out: {playing:true|false} when playback starts or stops; a flush
// always reports {playing:false}.
class PcmPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.current = null;
    this.pos = 0; // fractional read position in `current`
    this.step = 1; // source samples per output sample
    this.playing = false;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === "format") {
        this.step = m.sampleRate / sampleRate;
      } else if (m.type === "audio") {
        if (m.samples.length) this.queue.push(m.samples);
      } else if (m.type === "flush") {
        this.queue = [];
        this.current = null;
        this.pos = 0;
        this.playing = false;
        this.port.postMessage({ playing: false });
      }
    };
  }

  process(inputs, outputs) {
    const out = outputs[0][0];
    let written = 0;
    while (written < out.length) {
      if (this.current === null) {
        if (!this.queue.length) break;
        this.current = this.queue.shift();
      }
      const src = this.current;
      const i = Math.floor(this.pos);
      if (i >= src.length) {
        this.pos -= src.length;
        this.current = null;
        continue;
      }
      const frac = this.pos - i;
      const next = i + 1 < src.length ? src[i + 1] : src[i];
      out[written++] = src[i] + (next - src[i]) * frac;
      this.pos += this.step;
    }
    out.fill(0, written);
    if (written > 0 && !this.playing) {
      this.playing = true;
      this.port.postMessage({ playing: true });
    } else if (written < out.length && this.playing && this.current === null && !this.queue.length) {
      this.playing = false;
      this.port.postMessage({ playing: false });
    }
    return true;
  }
}

registerProcessor("pcm-player", PcmPlayer);
