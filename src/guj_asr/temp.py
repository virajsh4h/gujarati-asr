from hygiene import clean_text, is_my_audio_sane
import numpy as np

print(repr(clean_text("ક્રાઉન ઑફિસ, જે\u200b ફરિયાદ!")))
# expected: 'ક્રાઉન ઑફિસ જે ફરિયાદ'

print(is_my_audio_sane(np.zeros(16000), 16000))
print(is_my_audio_sane(np.ones(16000)*0.1, 16000))
print(is_my_audio_sane(np.ones(3200)*0.1, 16000))  
print(is_my_audio_sane(np.ones(1000)*0.1, 16000))

# use this file for stage 1 testing of @hygiene