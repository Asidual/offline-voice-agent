// Microphone capture: posts 20 ms blocks of Float32 mono samples (at the context's rate)
// to the main thread, which sends them as binary WebSocket frames.
class MicCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.blockSize = Math.round(sampleRate * 0.02);
    this.block = new Float32Array(this.blockSize);
    this.filled = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel) {
      for (let i = 0; i < channel.length; i++) {
        this.block[this.filled++] = channel[i];
        if (this.filled === this.blockSize) {
          this.port.postMessage(this.block, [this.block.buffer]);
          this.block = new Float32Array(this.blockSize);
          this.filled = 0;
        }
      }
    }
    return true; // outputs stay silent: the microphone is never played back
  }
}

registerProcessor("mic-capture", MicCapture);
