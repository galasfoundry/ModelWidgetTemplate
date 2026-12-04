// Audio classifier card for ONNX models (format onnx, kind audio-classification).
// The page turns a chosen file or a microphone clip into a 16-bit WAV at the
// model's sample rate, then asks /api/models/<id>/classify-audio. The server
// splits that WAV into fixed windows and runs onnxruntime on CPU.
let audioModels = [];
let audioModelId = null;
let audioFilling = false;
let audioRecorder = null;
let audioChunks = [];
let audioStream = null;
let recordedWav = null;

function renderAudioCard(payload) {
  const card = document.querySelector("#audio-card");
  if (!card) return;
  audioModels = [...(payload.models || []), ...(payload.excluded || [])].filter((model) => model.card === "audio");
  if (!audioModels.length) {
    card.hidden = true;
    return;
  }
  card.hidden = false;
  if (!audioModelId || !audioModels.some((model) => model.id === audioModelId)) {
    audioModelId = audioModels[0].id;
  }
  const select = document.querySelector("#audio-model");
  const selectLabel = document.querySelector("#audio-model-label");
  audioFilling = true;
  select.replaceChildren(
    ...audioModels.map((model) => {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = model.name;
      return option;
    }),
  );
  select.value = audioModelId;
  audioFilling = false;
  const several = audioModels.length > 1;
  select.hidden = !several;
  selectLabel.hidden = !several;
  showAudioModel(audioModels.find((model) => model.id === audioModelId));
}

function showAudioModel(model) {
  if (!model) return;
  audioModelId = model.id;
  document.querySelector("#audio-card-title").textContent = model.name;
  document.querySelector("#audio-card-source").textContent = model.hf_id
    ? `Hugging Face: ${model.hf_id}`
    : "";
  document.querySelector("#audio-card-licence").textContent = model.license_note || (model.license ? `Licence: ${model.license}` : "");
  document.querySelector("#audio-card-runtime").textContent = model.runtime_note || "";
  document.querySelector("#audio-card-score").textContent = model.score_note || "";
  const warning = document.querySelector("#audio-card-warning");
  const blocked = (model.reasons || []).filter((reason) => !/downloading still works/.test(reason));
  const missingRuntime = (model.reasons || []).some((reason) => /onnxruntime/.test(reason));
  if (missingRuntime) {
    warning.hidden = false;
    warning.textContent =
      "onnxruntime is not installed, so this classifier cannot run yet. The rest of the app, including GGUF chat, still works. Install the CPU build with: pip install onnxruntime (it is listed in requirements-optional.txt). Then restart the app.";
  } else if (!model.installed) {
    warning.hidden = false;
    warning.textContent = "Download this model from the list above (about 25 MB). Then you can classify a clip.";
  } else if (blocked.length) {
    warning.hidden = false;
    warning.textContent = blocked.join(" ");
  } else {
    warning.hidden = true;
    warning.textContent = "";
  }
  const runnable = model.installed && !missingRuntime && blocked.length === 0;
  document.querySelector("#audio-run").disabled = !runnable;
  document.querySelector("#audio-record").disabled = !runnable;
  document.querySelector("#audio-card").dataset.sampleRate = String(model.input_sample_rate || 24000);
}

function selectedAudioModel() {
  return audioModels.find((model) => model.id === audioModelId) || null;
}

function mixToMono(buffer) {
  const out = new Float32Array(buffer.length);
  const channels = buffer.numberOfChannels;
  for (let channel = 0; channel < channels; channel += 1) {
    const data = buffer.getChannelData(channel);
    for (let index = 0; index < data.length; index += 1) out[index] += data[index] / channels;
  }
  return out;
}

function resampleLinear(samples, srcRate, dstRate) {
  if (!srcRate || srcRate === dstRate) return samples;
  const count = Math.max(1, Math.round(samples.length * dstRate / srcRate));
  const out = new Float32Array(count);
  if (samples.length === 1) {
    out.fill(samples[0]);
    return out;
  }
  const scale = (samples.length - 1) / Math.max(1, count - 1);
  for (let index = 0; index < count; index += 1) {
    const position = index * scale;
    const left = Math.floor(position);
    const fraction = position - left;
    const right = Math.min(left + 1, samples.length - 1);
    out[index] = samples[left] + (samples[right] - samples[left]) * fraction;
  }
  return out;
}

function encodeWav(samples, rate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  function writeString(offset, text) {
    for (let index = 0; index < text.length; index += 1) view.setUint8(offset + index, text.charCodeAt(index));
  }
  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let index = 0; index < samples.length; index += 1, offset += 2) {
    const sample = Math.max(-1, Math.min(1, samples[index]));
    view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

async function audioToWav(source, targetRate) {
  // Ask the browser to decode straight to the model's rate. One resample,
  // done by the browser, is kinder to a bird call than decode-to-48 kHz
  // followed by a second linear downsample.
  let context;
  try {
    context = new AudioContext({ sampleRate: targetRate });
  } catch (error) {
    context = new AudioContext();
  }
  try {
    const bytes = source instanceof Blob ? await source.arrayBuffer() : await source.arrayBuffer();
    const decoded = await context.decodeAudioData(bytes.slice(0));
    const mono = mixToMono(decoded);
    const resampled = resampleLinear(mono, decoded.sampleRate, targetRate);
    return encodeWav(resampled, targetRate);
  } finally {
    if (context.close) await context.close();
  }
}

function setAudioStatus(text) {
  document.querySelector("#audio-card-status").textContent = text;
}

function showAudioResults(payload) {
  const list = document.querySelector("#audio-results");
  list.replaceChildren();
  const results = payload.results || [];
  if (!results.length) {
    setAudioStatus("No labels came back.");
    return;
  }
  const windows = payload.windows ? `${payload.windows} window(s)` : "one pass";
  setAudioStatus(`Done. ${windows}, highest score kept for each label.`);
  for (const row of results) {
    const item = document.createElement("li");
    const when = row.peak_start_s != null ? `, loudest at ${row.peak_start_s}s` : "";
    item.textContent = `${row.label}: ${row.score}${when}`;
    list.appendChild(item);
  }
}

async function classifyWav(wavBlob, label) {
  const model = selectedAudioModel();
  if (!model) return;
  const top = document.querySelector("#audio-topn");
  let topN = parseInt(top.value, 10);
  if (!Number.isFinite(topN) || topN < 1) topN = 5;
  if (topN > 50) topN = 50;
  top.value = String(topN);
  setAudioStatus(`Classifying ${label}…`);
  document.querySelector("#audio-run").disabled = true;
  try {
    const body = new FormData();
    body.append("audio", wavBlob, "clip.wav");
    body.append("top_n", String(topN));
    const response = await fetch(`/api/models/${encodeURIComponent(model.id)}/classify-audio`, {
      method: "POST",
      body,
    });
    const payload = await response.json();
    if (!response.ok) {
      setAudioStatus(payload.error || "The classifier could not score that clip.");
      document.querySelector("#audio-results").replaceChildren();
      return;
    }
    showAudioResults(payload);
  } catch (error) {
    setAudioStatus("Could not reach the local server.");
  } finally {
    const current = selectedAudioModel();
    document.querySelector("#audio-run").disabled = !(current && current.installed);
  }
}

async function onClassifyClick() {
  const file = document.querySelector("#audio-file").files[0];
  const targetRate = parseInt(document.querySelector("#audio-card").dataset.sampleRate || "24000", 10);
  if (recordedWav && !file) {
    await classifyWav(recordedWav, "the recording");
    return;
  }
  if (!file && !recordedWav) {
    setAudioStatus("Choose an audio file, or record a clip.");
    return;
  }
  const source = file || recordedWav;
  setAudioStatus("Reading the audio…");
  try {
    const wav = await audioToWav(source, targetRate);
    await classifyWav(wav, file ? file.name : "the recording");
  } catch (error) {
    if (file && /\.wav$/i.test(file.name)) {
      await classifyWav(file, file.name);
      return;
    }
    setAudioStatus("Could not read that audio in the browser. Use a WAV file.");
  }
}

async function onRecordClick() {
  const button = document.querySelector("#audio-record");
  if (audioRecorder && audioRecorder.state === "recording") {
    audioRecorder.stop();
    button.textContent = "Record";
    button.classList.remove("recording");
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setAudioStatus("This browser cannot record from the microphone.");
    return;
  }
  try {
    audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (error) {
    setAudioStatus("The microphone was not available. You can still choose a file.");
    return;
  }
  audioChunks = [];
  recordedWav = null;
  audioRecorder = new MediaRecorder(audioStream);
  audioRecorder.ondataavailable = (event) => {
    if (event.data && event.data.size) audioChunks.push(event.data);
  };
  audioRecorder.onstop = async () => {
    if (audioStream) audioStream.getTracks().forEach((track) => track.stop());
    const blob = new Blob(audioChunks, { type: audioRecorder.mimeType || "audio/webm" });
    const targetRate = parseInt(document.querySelector("#audio-card").dataset.sampleRate || "24000", 10);
    try {
      recordedWav = await audioToWav(blob, targetRate);
      document.querySelector("#audio-file").value = "";
      setAudioStatus("Recording ready. Press Classify.");
    } catch (error) {
      recordedWav = null;
      setAudioStatus("The recording could not be read. Try a WAV file instead.");
    }
  };
  audioRecorder.start();
  button.textContent = "Stop";
  button.classList.add("recording");
  setAudioStatus("Recording… press Stop when you are done.");
}

document.querySelector("#audio-model").addEventListener("change", (event) => {
  if (audioFilling) return;
  showAudioModel(audioModels.find((model) => model.id === event.target.value));
  recordedWav = null;
  document.querySelector("#audio-results").replaceChildren();
  setAudioStatus("");
});
document.querySelector("#audio-run").addEventListener("click", onClassifyClick);
document.querySelector("#audio-record").addEventListener("click", onRecordClick);
document.querySelector("#audio-file").addEventListener("change", () => {
  recordedWav = null;
});
