import tensorflow as tf
from tensorflow.keras.models import load_model

try:
    model = load_model('waste_model.h5', compile=False)
    print('Loaded without custom objects')
except Exception as e:
    print('Load failed:', type(e).__name__, e)
    try:
        model = load_model(
            'waste_model.h5',
            compile=False,
            custom_objects={'TrueDivide': tf.keras.layers.Lambda(lambda x: x / 255.0)},
        )
        print('Loaded with custom object TrueDivide -> Lambda')
    except Exception as e:
        print('Custom load failed:', type(e).__name__, e)
