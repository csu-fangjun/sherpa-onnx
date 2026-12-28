// Copyright (c)  2024  Xiaomi Corporation
import 'dart:ffi';
import 'dart:typed_data';
import 'package:ffi/ffi.dart';

import './sherpa_onnx_bindings.dart';
import './vad_config.dart';
import './online_stream.dart';

export './vad_config.dart';

/// Circular sample buffer used by VAD-related pipelines.
class CircularBuffer {
  CircularBuffer.fromPtr({required this.ptr});

  CircularBuffer._({required this.ptr});

  /// The user has to invoke CircularBuffer.free() on the returned instance
  /// to avoid memory leak.
  factory CircularBuffer({required int capacity}) {
    assert(capacity > 0, 'capacity is $capacity');

    if (SherpaOnnxBindings.createCircularBuffer == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final p =
        SherpaOnnxBindings.createCircularBuffer?.call(capacity) ?? nullptr;

    if (p == nullptr) {
      throw Exception(
          "Failed to create circular buffer. Please check your config");
    }

    return CircularBuffer._(ptr: p);
  }

  /// Release the native buffer.
  void free() {
    if (SherpaOnnxBindings.destroyCircularBuffer == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.destroyCircularBuffer?.call(ptr);
    ptr = nullptr;
  }

  /// Append samples to the tail of the buffer.
  void push(Float32List data) {
    if (SherpaOnnxBindings.circularBufferPush == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }

    final n = data.length;
    final Pointer<Float> p = calloc<Float>(n);

    final pList = p.asTypedList(n);
    pList.setAll(0, data);

    SherpaOnnxBindings.circularBufferPush?.call(ptr, p, n);

    calloc.free(p);
  }

  /// Copy [n] samples starting at [startIndex].
  Float32List get({required int startIndex, required int n}) {
    if (SherpaOnnxBindings.circularBufferGet == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return Float32List(0);
    }

    final Pointer<Float> p =
        SherpaOnnxBindings.circularBufferGet?.call(ptr, startIndex, n) ??
            nullptr;

    if (p == nullptr) {
      return Float32List(0);
    }

    final pList = p.asTypedList(n);
    final Float32List ans = Float32List.fromList(pList);

    SherpaOnnxBindings.circularBufferFree?.call(p);

    return ans;
  }

  /// Drop [n] samples from the head of the buffer.
  void pop(int n) {
    if (SherpaOnnxBindings.circularBufferPop == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.circularBufferPop?.call(ptr, n);
  }

  /// Clear the buffer contents.
  void reset() {
    if (SherpaOnnxBindings.circularBufferReset == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.circularBufferReset?.call(ptr);
  }

  int get size {
    if (SherpaOnnxBindings.circularBufferSize == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return 0;
    }

    return SherpaOnnxBindings.circularBufferSize?.call(ptr) ?? 0;
  }

  int get head {
    if (SherpaOnnxBindings.circularBufferHead == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return 0;
    }

    return SherpaOnnxBindings.circularBufferHead?.call(ptr) ?? 0;
  }

  Pointer<SherpaOnnxCircularBuffer> ptr;
}

/// Voice activity detector that emits [SpeechSegment] objects.
/// Create one [OnlineStream] per audio source with [createStream]. Feed chunks
/// through the stream, process each ready window, and drain its queue after
/// each [process] call. [flush] finalizes trailing speech; drain again afterward.
/// Free streams before their detector. Omitting an optional stream argument
/// uses a lazily created default stream owned by this detector.
class VoiceActivityDetector {
  VoiceActivityDetector.fromPtr({required this.ptr, required this.config});

  VoiceActivityDetector._({required this.ptr, required this.config});

  factory VoiceActivityDetector(
      {required VadModelConfig config, required double bufferSizeInSeconds}) {
    if (SherpaOnnxBindings.createVoiceActivityDetector == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final c = calloc<SherpaOnnxVadModelConfig>();

    final sileroVadModelPtr = config.sileroVad.model.toNativeUtf8();
    c.ref.sileroVad.model = sileroVadModelPtr;

    c.ref.sileroVad.threshold = config.sileroVad.threshold;
    c.ref.sileroVad.minSilenceDuration = config.sileroVad.minSilenceDuration;
    c.ref.sileroVad.minSpeechDuration = config.sileroVad.minSpeechDuration;
    c.ref.sileroVad.windowSize = config.sileroVad.windowSize;
    c.ref.sileroVad.maxSpeechDuration = config.sileroVad.maxSpeechDuration;

    final tenVadModelPtr = config.tenVad.model.toNativeUtf8();
    c.ref.tenVad.model = tenVadModelPtr;

    c.ref.tenVad.threshold = config.tenVad.threshold;
    c.ref.tenVad.minSilenceDuration = config.tenVad.minSilenceDuration;
    c.ref.tenVad.minSpeechDuration = config.tenVad.minSpeechDuration;
    c.ref.tenVad.windowSize = config.tenVad.windowSize;
    c.ref.tenVad.maxSpeechDuration = config.tenVad.maxSpeechDuration;

    c.ref.sampleRate = config.sampleRate;
    c.ref.numThreads = config.numThreads;

    final providerPtr = config.provider.toNativeUtf8();
    c.ref.provider = providerPtr;

    c.ref.debug = config.debug ? 1 : 0;

    final fireRedVadModelPtr = config.fireRedVad.model.toNativeUtf8();
    c.ref.fireRedVad.model = fireRedVadModelPtr;

    c.ref.fireRedVad.threshold = config.fireRedVad.threshold;
    c.ref.fireRedVad.minSilenceDuration = config.fireRedVad.minSilenceDuration;
    c.ref.fireRedVad.minSpeechDuration = config.fireRedVad.minSpeechDuration;
    c.ref.fireRedVad.maxSpeechDuration = config.fireRedVad.maxSpeechDuration;

    final ptr = SherpaOnnxBindings.createVoiceActivityDetector
            ?.call(c, bufferSizeInSeconds) ??
        nullptr;

    calloc.free(fireRedVadModelPtr);
    calloc.free(providerPtr);
    calloc.free(tenVadModelPtr);
    calloc.free(sileroVadModelPtr);
    calloc.free(c);

    if (ptr == nullptr) {
      throw Exception("Failed to create vad. Please check your config");
    }

    return VoiceActivityDetector._(ptr: ptr, config: config);
  }

  void free() {
    if (SherpaOnnxBindings.destroyVoiceActivityDetector == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }
    _defaultStream?.free();
    _defaultStream = null;
    SherpaOnnxBindings.destroyVoiceActivityDetector?.call(ptr);
    ptr = nullptr;
  }

  void acceptWaveform(Float32List samples) {
    if (ptr == nullptr) {
      return;
    }

    final stream = _getStream();
    final rate = sampleRate;
    final chunkSize = rate ~/ 5;
    final step = chunkSize > 0 ? chunkSize : 1;
    for (var start = 0; start < samples.length; start += step) {
      final end =
          (start + step < samples.length) ? start + step : samples.length;
      stream.acceptWaveform(
        samples: Float32List.sublistView(samples, start, end),
        sampleRate: rate,
      );
      while (isReady(stream)) {
        process(stream);
      }
    }
  }

  bool isEmpty([OnlineStream? stream]) {
    if (ptr == nullptr) {
      return true;
    }

    return SherpaOnnxBindings.voiceActivityDetectorEmptyWithStream!
            .call(ptr, _getStream(stream).ptr) ==
        1;
  }

  bool isDetected([OnlineStream? stream]) {
    if (ptr == nullptr) {
      return false;
    }

    return SherpaOnnxBindings.voiceActivityDetectorDetectedWithStream!
            .call(ptr, _getStream(stream).ptr) ==
        1;
  }

  void pop([OnlineStream? stream]) {
    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.voiceActivityDetectorPopWithStream!
        .call(ptr, _getStream(stream).ptr);
  }

  void clear([OnlineStream? stream]) {
    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.voiceActivityDetectorClearWithStream!
        .call(ptr, _getStream(stream).ptr);
  }

  SpeechSegment front([OnlineStream? stream]) {
    if (ptr == nullptr) {
      return SpeechSegment(samples: Float32List(0), start: 0);
    }

    return _copySegment(SherpaOnnxBindings.voiceActivityDetectorFrontWithStream!
        .call(ptr, _getStream(stream).ptr));
  }

  void reset([OnlineStream? stream]) {
    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.voiceActivityDetectorResetWithStream!
        .call(ptr, _getStream(stream).ptr);
  }

  /// Finish input and finalize trailing speech. Drain the queue afterward even
  /// when [isReady] returns false. Call [reset] before accepting another input.
  void flush([OnlineStream? stream]) {
    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.voiceActivityDetectorFlushWithStream!
        .call(ptr, _getStream(stream).ptr);
  }

  /// Model sample rate, read from the loaded model.
  int get sampleRate =>
      SherpaOnnxBindings.voiceActivityDetectorSampleRate!.call(ptr);

  /// Create an independent input stream. Only use it with this detector.
  /// Free the stream before freeing the detector.
  OnlineStream createStream() {
    final p = SherpaOnnxBindings.voiceActivityDetectorCreateStream!.call(ptr);
    if (p == nullptr) {
      throw StateError('Failed to create VAD stream');
    }
    return OnlineStream(ptr: p);
  }

  OnlineStream _getStream([OnlineStream? stream]) {
    if (stream != null) {
      return stream;
    }
    return _defaultStream ??= createStream();
  }

  bool isReady(OnlineStream stream) =>
      SherpaOnnxBindings.voiceActivityDetectorIsReady!.call(ptr, stream.ptr) ==
      1;

  /// Process one ready window. Check speech state and drain the segment queue
  /// immediately after each call, before processing the next window.
  /// After flush(stream), drain finalized segments even if isReady is false.
  void process(OnlineStream stream) {
    SherpaOnnxBindings.voiceActivityDetectorProcess!.call(ptr, stream.ptr);
  }

  /// Copy the ongoing segment, independently of the completed-segment queue.
  SpeechSegment currentSegment([OnlineStream? stream]) => _copySegment(
      SherpaOnnxBindings.voiceActivityDetectorCurrentSegmentWithStream!
          .call(ptr, _getStream(stream).ptr));

  SpeechSegment _copySegment(Pointer<SherpaOnnxSpeechSegment> p) {
    if (p == nullptr) {
      return SpeechSegment(samples: Float32List(0), start: 0);
    }
    final segment = SpeechSegment(
        samples: Float32List.fromList(p.ref.samples.asTypedList(p.ref.n)),
        start: p.ref.start);
    SherpaOnnxBindings.destroySpeechSegment!.call(p);
    return segment;
  }

  Pointer<SherpaOnnxVoiceActivityDetector> ptr;
  final VadModelConfig config;
  OnlineStream? _defaultStream;
}
