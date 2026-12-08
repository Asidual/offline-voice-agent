// Agent audio playback: a queue of Float32 chunks at the server's rate, resampled linearly to
// the context's rate. Messages in: {type:"format", sampleRate}, {type:"audio", samples},
// {type:"flush"}, {type:"meter", on:<bool>}. Messages out: {playing:true|false} when playback
// starts or stops; a flush always reports {playing:false}. With the meter on (the cockpit turns it
// on; the engineering page never does), also {level:<rms>} every 20 ms while there is sound, and
// one {level:0} when it stops: these never carry a `playing` key.
class PcmPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.current = null;
    this.pos = 0; // fractional read position in `current`
    this.step = 1; // source samples per output sample
    this.playing = false;
    this.meter = false;
    this.meterBlock = Math.round(sampleRate * 0.02); // output samples per level message
    this.meterN = 0;
    this.meterSum = 0;
    this.meterLast = 0;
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
      } else if (m.type === "meter") {
        this.meter = m.on === true;
        this.meterN = 0;
        this.meterSum = 0;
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
    if (this.meter) this.measure(out);
    if (written > 0 && !this.playing) {
      this.playing = true;
      this.port.postMessage({ playing: true });
    } else if (written < out.length && this.playing && this.current === null && !this.queue.length) {
      this.playing = false;
      this.port.postMessage({ playing: false });
    }
    return true;
  }

  measure(out) {
    for (let i = 0; i < out.length; i++) this.meterSum += out[i] * out[i];
    this.meterN += out.length;
    if (this.meterN < this.meterBlock) return;
    const level = Math.sqrt(this.meterSum / this.meterN);
    this.meterN = 0;
    this.meterSum = 0;
    if (level > 0 || this.meterLast > 0) this.port.postMessage({ level });
    this.meterLast = level;
  }
}

registerProcessor("pcm-player", PcmPlayer);
