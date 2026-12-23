/**
 * Lightweight procedural Web Audio synthesizer for gentle afternoon campus park breeze.
 * Requires zero external MP3 files and cleanly releases audio nodes on stop/unmount.
 */
export class AmbientWindAudio {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private sourceNode: AudioBufferSourceNode | null = null;
  private lfo1: OscillatorNode | null = null;
  private lfo2: OscillatorNode | null = null;
  private running = false;

  public async setEnabled(enable: boolean): Promise<boolean> {
    if (enable) {
      await this.start();
      return this.running;
    }
    this.stop();
    return false;
  }

  private async start(): Promise<void> {
    if (this.running && this.ctx) {
      if (this.ctx.state === "suspended") {
        await this.ctx.resume();
      }
      return;
    }

    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    // Generate 5 seconds of smooth Brownian/pink-ish wind noise
    const sampleRate = ctx.sampleRate;
    const length = sampleRate * 5;
    const buffer = ctx.createBuffer(2, length, sampleRate);

    for (let ch = 0; ch < 2; ch += 1) {
      const data = buffer.getChannelData(ch);
      let lastOut = 0;
      for (let i = 0; i < length; i += 1) {
        const white = Math.random() * 2 - 1;
        lastOut = (lastOut + 0.024 * white) / 1.024;
        // Crossfade loop seam smoothly over first/last 0.25s
        data[i] = lastOut * 2.4;
      }
      const fadeSamples = Math.floor(sampleRate * 0.25);
      for (let i = 0; i < fadeSamples; i += 1) {
        const t = i / fadeSamples;
        data[i] = data[i] * t + data[length - fadeSamples + i] * (1 - t);
      }
    }

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.loop = true;

    // Warm low-mid park breeze filter + high tree-leaf rustle band
    const breezeFilter = ctx.createBiquadFilter();
    breezeFilter.type = "bandpass";
    breezeFilter.frequency.value = 290;
    breezeFilter.Q.value = 0.85;

    const leafFilter = ctx.createBiquadFilter();
    leafFilter.type = "bandpass";
    leafFilter.frequency.value = 880;
    leafFilter.Q.value = 1.4;

    const leafGain = ctx.createGain();
    leafGain.gain.value = 0.22;

    // Slow organic wind-gust modulation
    const lfo1 = ctx.createOscillator();
    lfo1.type = "sine";
    lfo1.frequency.value = 0.11;
    const lfo1Gain = ctx.createGain();
    lfo1Gain.gain.value = 120;
    lfo1.connect(lfo1Gain);
    lfo1Gain.connect(breezeFilter.frequency);

    const lfo2 = ctx.createOscillator();
    lfo2.type = "sine";
    lfo2.frequency.value = 0.07;
    const lfo2Gain = ctx.createGain();
    lfo2Gain.gain.value = 240;
    lfo2.connect(lfo2Gain);
    lfo2Gain.connect(leafFilter.frequency);

    const master = ctx.createGain();
    master.gain.setValueAtTime(0.0001, ctx.currentTime);
    master.gain.exponentialRampToValueAtTime(0.09, ctx.currentTime + 0.8);

    source.connect(breezeFilter);
    source.connect(leafFilter);
    breezeFilter.connect(master);
    leafFilter.connect(leafGain);
    leafGain.connect(master);
    master.connect(ctx.destination);

    source.start();
    lfo1.start();
    lfo2.start();

    this.ctx = ctx;
    this.masterGain = master;
    this.sourceNode = source;
    this.lfo1 = lfo1;
    this.lfo2 = lfo2;
    this.running = true;
  }

  public stop(): void {
    if (!this.ctx || !this.running) {
      return;
    }
    const ctx = this.ctx;
    try {
      if (this.masterGain) {
        this.masterGain.gain.cancelScheduledValues(ctx.currentTime);
        this.masterGain.gain.setValueAtTime(Math.max(0.0001, this.masterGain.gain.value), ctx.currentTime);
        this.masterGain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.25);
      }
    } catch {
      // ignore ramp errors on closing context
    }
    const src = this.sourceNode;
    const l1 = this.lfo1;
    const l2 = this.lfo2;
    this.running = false;
    this.ctx = null;
    this.masterGain = null;
    this.sourceNode = null;
    this.lfo1 = null;
    this.lfo2 = null;

    window.setTimeout(() => {
      try {
        src?.stop();
        l1?.stop();
        l2?.stop();
        void ctx.close();
      } catch {
        // already closed
      }
    }, 280);
  }
}
