program machine_translation;

{$mode objfpc}

{
Usage:

Please visit https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models
for available machine translation models. The following uses the INT4
VoxNexus-MT model as an example:

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2

The model is subject to the VoxNexus MT Community License 1.0 and Google
Gemma Terms. Read the license files before using or redistributing it.

Run ./run.sh to build and run this example.
}

uses
  sherpa_onnx;

function ProgressCallback(
  Chunk: PSherpaOnnxOfflineTranslationChunkResult; Progress: Single;
  UserData: Pointer): Integer; cdecl;
begin
  WriteLn('Chunk ', Progress * 100:0:0, '% [', Chunk^.SourceBegin, ':',
    Chunk^.SourceEnd, ']');
  WriteLn('Source: ', AnsiString(Chunk^.SourceText));
  WriteLn('Target: ', AnsiString(Chunk^.Text));
  WriteLn('Input tokens: ', Chunk^.InputTokens, ', output tokens: ',
    Chunk^.GeneratedTokens, ', finish: ', AnsiString(Chunk^.FinishReason),
    ', token IDs: ', Chunk^.NumTokenIds);
  Result := 1;
end;

var
  Config: TSherpaOnnxOfflineMachineTranslationConfig;
  Translator: TSherpaOnnxOfflineMachineTranslation;
  Stream: Pointer;
  TranslationResult: PSherpaOnnxOfflineTranslationResult;
begin
  Config := Default(TSherpaOnnxOfflineMachineTranslationConfig);
  Config.Model.VoxNexus.Encoder := './sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx';
  Config.Model.VoxNexus.Decoder := './sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx';
  Config.Model.VoxNexus.Tokenizer := './sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json';
  Config.Model.NumThreads := 1;
  Config.Model.Provider := 'cpu';
  Config.SourceLanguage := 'en';
  Config.TargetLanguage := 'zh';
  Config.MaxSourceTokens := 64;
  Config.MaxNewTokens := 128;
  Config.SplitText := 1;
  Translator := TSherpaOnnxOfflineMachineTranslation.Create(Config);
  Stream := Translator.CreateStream;
  Translator.SetSourceText(Stream,
    'Most of us take life for granted. We know that one day we must die, but usually we picture that day as far in the future. When we are in buoyant health, death is all but unimaginable. We seldom think of it. The days stretch out in an endless vista. So we go about our petty tasks, hardly aware of our listless attitude toward life.');
  Translator.SetOption(Stream, 'max_source_tokens', '64');
  if Translator.HasOption(Stream, 'max_source_tokens') then
    WriteLn('max_source_tokens = ',
      Translator.GetOption(Stream, 'max_source_tokens'));
  Translator.TranslateStream(Stream, @ProgressCallback);
  TranslationResult := Translator.GetResult(Stream);
  if TranslationResult <> nil then
  begin
    WriteLn('Translation: ', AnsiString(TranslationResult^.Text));
    WriteLn('Complete: ', TranslationResult^.Complete <> 0);
    WriteLn('Cancelled: ', TranslationResult^.Cancelled <> 0);
    WriteLn('Input tokens: ', TranslationResult^.InputTokens);
    WriteLn('Generated tokens: ', TranslationResult^.GeneratedTokens);
    Translator.DestroyResult(TranslationResult);
  end;
  Translator.DestroyStream(Stream);
  Translator.Free;
end.
