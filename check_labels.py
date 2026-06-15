import joblib, librosa, numpy as np, os

m = joblib.load('rf_model.pkl')

def feat(p):
    y, _ = librosa.load(p, sr=16000, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=16000, n_mfcc=40)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    c = np.concatenate([mfcc, d1, d2], axis=0)
    return np.concatenate([c.mean(1), c.std(1)])

real_dir = 'dataset/for-original/for-original/testing/real'
fake_dir = 'dataset/for-original/for-original/testing/fake'

real_files = os.listdir(real_dir)[:20]
fake_files = os.listdir(fake_dir)[:20]

real_preds = [m.predict(feat(os.path.join(real_dir, f)).reshape(1,-1))[0] for f in real_files]
fake_preds = [m.predict(feat(os.path.join(fake_dir, f)).reshape(1,-1))[0] for f in fake_files]

print('Classes:', m.classes_)
print('Real files predictions:', real_preds)
print('Fake files predictions:', fake_preds)
print(f'\nReal → 0 count: {real_preds.count(0)}/20, → 1 count: {real_preds.count(1)}/20')
print(f'Fake → 0 count: {fake_preds.count(0)}/20, → 1 count: {fake_preds.count(1)}/20')
