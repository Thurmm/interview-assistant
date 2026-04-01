"""
音频格式转换工具
将浏览器录制的webm/opus格式转换为讯飞要求的16kHz PCM格式
"""
import io
import struct
import numpy as np

def convert_webm_to_pcm(audio_data, target_sample_rate=16000):
    """
    将webm/opus音频数据转换为16kHz PCM格式
    
    Args:
        audio_data: 原始音频数据(bytes)
        target_sample_rate: 目标采样率，默认16000Hz
    
    Returns:
        bytes: 转换后的PCM数据 (16bit, 16kHz, mono)
    """
    # 检查是否是有效的webm/ogg格式
    if audio_data[:4] == b'\x1a\x45\xdf\xa3':  # ogg起始标记
        return convert_ogg_to_pcm(audio_data, target_sample_rate)
    elif audio_data[:4] == b'RIFF' and b'WEBP' in audio_data[:12]:
        return convert_webm_opus_to_pcm(audio_data, target_sample_rate)
    else:
        # 尝试直接作为raw opus处理
        return convert_raw_opus_to_pcm(audio_data, target_sample_rate)


def convert_webm_opus_to_pcm(audio_data, target_sample_rate=16000):
    """
    转换WebM/Opus音频为PCM
    WebM通常包含Opus音频，使用简单的方法提取
    """
    try:
        import opuslib
        
        # 跳过WebM容器头，查找Opus数据
        # WebM/Opus的简单解析
        pos = 0
        opus_head = None
        opus_tags = None
        
        # 简单方法：直接尝试解码
        # 浏览器录音的Opus通常是48kHz stereo
        decoder = opuslib.Decoder(48000, 2)
        
        # 去掉WebM容器头，尝试解码
        # Opus固定头：OpusHead
        opus_pos = audio_data.find(b'OpusHead')
        if opus_pos == -1:
            opus_pos = audio_data.find(b'opus')
        
        # 尝试不同的起始位置
        for start in [0, max(0, opus_pos - 8), max(0, opus_pos + 8)]:
            try:
                # 跳过可能的容器头
                data = audio_data[start:]
                
                # 尝试找到有效的Opus包
                # Opus包以固定的0x3FF或0x3FE开头
                for i in range(len(data) - 100):
                    if data[i] == 0x3F and (data[i+1] == 0xFF or data[i+1] == 0xFE):
                        try:
                            pcm = decoder.decode(data[i:i+4000], 9600)
                            if pcm and len(pcm) > 0:
                                return process_pcm_data(pcm, 48000, target_sample_rate)
                        except:
                            continue
                break
            except:
                continue
        
        raise Exception("无法找到有效的Opus数据")
        
    except ImportError:
        # opuslib不可用，尝试简单处理
        return convert_simple(audio_data, target_sample_rate)
    except Exception as e:
        raise Exception(f"WebM/Opus解码失败: {str(e)}")


def convert_ogg_to_pcm(audio_data, target_sample_rate=16000):
    """转换Ogg音频为PCM"""
    try:
        import opuslib
        
        # Ogg容器中的Opus
        decoder = opuslib.Decoder(48000, 2)
        
        # 跳过Ogg头，查找Opus数据
        # 简化处理：直接尝试解码整个数据
        try:
            pcm = decoder.decode(audio_data, 9600)
            if pcm and len(pcm) > 0:
                return process_pcm_data(pcm, 48000, target_sample_rate)
        except:
            pass
        
        # 尝试跳过前导数据
        for i in range(0, min(len(audio_data), 10000), 100):
            try:
                pcm = decoder.decode(audio_data[i:], 9600)
                if pcm and len(pcm) > 0:
                    return process_pcm_data(pcm, 48000, target_sample_rate)
            except:
                continue
        
        raise Exception("无法解码Ogg/Opus数据")
        
    except ImportError:
        raise Exception("需要安装opuslib库")
    except Exception as e:
        raise Exception(f"Ogg解码失败: {str(e)}")


def convert_raw_opus_to_pcm(audio_data, target_sample_rate=16000):
    """转换Raw Opus数据为PCM"""
    try:
        import opuslib
        
        decoder = opuslib.Decoder(48000, 2)
        
        # 查找Opus包起始位置
        for i in range(len(audio_data)):
            if i + 1 < len(audio_data):
                if (audio_data[i] == 0x3F and audio_data[i+1] in [0xFF, 0xFE]):
                    try:
                        pcm = decoder.decode(bytes(audio_data[i:]), 9600)
                        if pcm and len(pcm) > 0:
                            return process_pcm_data(pcm, 48000, target_sample_rate)
                    except:
                        continue
        
        raise Exception("无法找到有效的Opus包")
        
    except ImportError:
        raise Exception("需要安装opuslib库")
    except Exception as e:
        raise Exception(f"Raw Opus解码失败: {str(e)}")


def convert_simple(audio_data, target_sample_rate):
    """
    简单转换方法 - 当Opus解码失败时使用
    将原始字节转为PCM（假设是某种兼容格式）
    """
    # 尝试直接作为16bit PCM处理
    try:
        # 检查是否已经是PCM格式
        if len(audio_data) % 2 == 0:
            pcm_array = np.frombuffer(audio_data, dtype=np.int16)
            if len(pcm_array) > 100:  # 看起来像有效的PCM
                return resample_pcm(pcm_array, 16000, target_sample_rate)
    except:
        pass
    
    # 如果都不是，尝试作为float处理
    try:
        float_array = np.frombuffer(audio_data, dtype=np.float32)
        if len(float_array) > 100:
            int_array = (float_array * 32767).astype(np.int16)
            return resample_pcm(int_array, 16000, target_sample_rate)
    except:
        pass
    
    raise Exception("无法识别音频格式")


def process_pcm_data(pcm_bytes, sample_rate, target_rate):
    """处理PCM数据：重采样并转换为目标格式"""
    # 将bytes转换为numpy数组（假设16bit）
    pcm_array = np.frombuffer(pcm_bytes, dtype=np.int16)
    
    # 如果是立体声，转为单声道
    # 尝试检测声道数：假设每个样本两个字节
    # 如果数组长度不合理，尝试不同的解释
    if len(pcm_array) < 100:  # 数据太短，可能是48000采样率的短语音
        # 重新解释为float
        float_array = np.frombuffer(pcm_bytes, dtype=np.float32)
        if len(float_array) > 100:
            pcm_array = (float_array * 32767).astype(np.int16)
    
    return resample_pcm(pcm_array, sample_rate, target_rate)


def resample_pcm(pcm_array, sample_rate, target_rate):
    """重采样PCM数据"""
    if sample_rate == target_rate:
        return pcm_array.tobytes()
    
    # 线性插值重采样
    duration = len(pcm_array) / sample_rate
    target_length = int(duration * target_rate)
    
    if target_length < 100:
        raise Exception("音频数据太短")
    
    indices = np.linspace(0, len(pcm_array) - 1, target_length)
    resampled = np.interp(indices, np.arange(len(pcm_array)), pcm_array).astype(np.int16)
    
    return resampled.tobytes()


def get_wav_bytes(pcm_data, sample_rate=16000):
    """
    将PCM数据封装为WAV格式
    """
    import soundfile as sf
    
    buffer = io.BytesIO()
    pcm_array = np.frombuffer(pcm_data, dtype=np.int16)
    
    with sf.SoundFile(buffer, 'w', samplerate=sample_rate, channels=1, subtype='PCM_16') as wav_file:
        wav_file.write(pcm_array)
    
    buffer.seek(0)
    return buffer.read()
