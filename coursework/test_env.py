import numpy as np
import matplotlib.pylab as plt
import matplotlib

def low_pass_filter(freqs):
    '''
    Returns a low pass filter/rect signal of the same length as freqs. 
    The filter is 1 for the innermost 1/3 of its length and 0 elsewhere.
    FREQS is a discrete-time signal represented as a numpy array of some length.
    Your solution should perform some operation of freqs and return a numpy array
    of the same length.
    '''
    full = len(freqs)
    rect = np.ones(full)
    for i in range((full + 1) // 3):
        rect[i] = 0
        rect[full - i - 1] = 0
    
    return rect

    
def finite_sample(signal):
    '''
    Performs a limited bandwidth sampling of the signal by zeroing out 
    the first and last 3rds of the frequency domain (FFT) of the signal.
    '''
    X_omega = np.fft.fftshift(np.fft.fft(signal))
   
    filter = low_pass_filter(X_omega)
    sampled = X_omega * filter
    return np.fft.ifft(np.fft.ifftshift(sampled))



def discrete_sample(signal, k):
    '''
    Samples every kth value of the frequency domain (i.e. zeros
    out the other values) and reconstructs the signal.
    '''
    ksp = np.fft.fftc(signal)
    ksp_sampled = np.zeros((len(ksp) + 1)//k)
    
    index = 0
    s_index = 0
    while (index < len(signal)):
        ksp_sampled[s_index] = ksp[index]
        index += k
        s_index += 1
    
    return np.fft.ifftc(ksp_sampled)


def fftc(f):
    return np.fft.fftshift(np.fft.fft(np.fft.ifftshift(f)))

def ifftc(F):
    return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(F)))

def discrete_sample(signal, k):
    '''
    Samples every kth value of the frequency domain (i.e. zeros
    out the other values) and reconstructs the signal.
    '''
    ksp = fftc(signal)
    ksp_sampled = None
    
    
    freq_impulse = np.array([1 if x%k == 0 else 0 for x in range(len(ksp))])
    ksp_sampled = freq_impulse * ksp
    
    return ifftc(ksp_sampled)

testcase = discrete_sample(np.array([0,0,1,0,0]), 2)
testcase2 = discrete_sample(np.array([-1, 0, 1, 0, 10]), 3)
"""print(testcase2)"""

def dft2d(x):
    M, N = x.shape
    X = np.zeros(x.shape, dtype=np.complex128) # output array - have to declare as complex so it's not cast to real
    
    for k in range(M):
        for l in range(N):
            sum = 0
            for m in range(M):
                for n in range(N):
                    sum += x[m][n] * np.exp(-1j * 2 * np.pi * ((m * k)/M + (n * l)/N))
            X[k][l] = sum
        

    
    return X

b = np.array([[1, 2, 3], [4, 5, 6]])
"""
print(dft2d(b))
print(np.fft.fft2(b))"""

def ifft2d(X):
    ax = np.fft.ifft(X, axis=0)

    
    for l in range(len(ax)):
        ax[l] = np.fft.ifft(ax[l])
    x = np.array(ax)
    return x
"""
print("custom: ", ifft2d(b))
print("original: ", np.fft.ifft2(b))
"""
X, Y = np.meshgrid(np.linspace(-50,50,100), np.linspace(-50,50,100))
print(f"X: {X} \n Y: {Y}")