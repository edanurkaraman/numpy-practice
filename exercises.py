import numpy as np
from io import StringIO
from itertools import product

# ============================================================
# ORTA SEVİYE
# ============================================================

def alistirma_01():
    """30 elemanlı rastgele vektör oluştur ve ortalamasını bul"""
    z = np.random.random(30)
    print("Vektör:", z)
    print("Ortalama:", z.mean())
    return z.mean()


def alistirma_02():
    """10x10 matris oluştur, kenarlar 1, içi 0 olsun"""
    m = np.ones((10, 10))
    m[1:-1, 1:-1] = 0
    return m


def alistirma_03():
    """5x5 birler matrisine dışına 0 çerçeve ekle"""
    return np.pad(np.ones((5, 5)), pad_width=1)


def alistirma_04():
    """NaN ve infinity davranışları"""
    print("0 * np.nan =", 0 * np.nan)
    print("np.nan == np.nan =", np.nan == np.nan)
    print("np.inf > np.nan =", np.inf > np.nan)
    print("np.nan - np.nan =", np.nan - np.nan)
    print("np.nan in set =", np.nan in set([np.nan]))
    print("0.3 == 3*0.1 =", 0.3 == 3 * 0.1)


def alistirma_05():
    """8x8 dama tahtası"""
    z = np.zeros((8, 8), int)
    z[1::2, ::2] = 1
    z[::2, 1::2] = 1
    return z


def alistirma_06():
    """(6,7,8) boyutlu arrayde 100. indexin koordinatı"""
    return np.unravel_index(100, (6, 7, 8))


def alistirma_07():
    """Normalize et"""
    m = np.random.random((5, 5))
    return (m - m.mean()) / m.std()


def alistirma_08():
    """Matris çarpımı"""
    a = np.random.random((5, 3))
    b = np.random.random((3, 2))
    return a @ b


def alistirma_09():
    """3-8 arası negatif"""
    z = np.arange(11)
    z[(z >= 3) & (z <= 8)] *= -1
    return z


def alistirma_10():
    """NumPy operatör davranışları"""
    z = np.arange(5)
    print("z**z =", z ** z)
    print("2<<z>>2 =", 2 << z >> 2)
    print("z<-z =", z < -z)
    print("1j*z =", 1j * z)
    print("z/1/1 =", z / 1 / 1)


# ============================================================
# ORTA-İLERİ
# ============================================================

def alistirma_11():
    z = np.random.uniform(-10, 10, 10)
    return np.copysign(np.ceil(np.abs(z)), z)


def alistirma_12():
    a = np.random.randint(0, 10, 10)
    b = np.random.randint(0, 10, 10)
    return np.intersect1d(a, b)


def alistirma_13():
    t = np.datetime64('today')
    return t, t + 1, t - 1


def alistirma_14():
    A = np.array([1, 1, 1], float)
    B = np.array([2, 2, 2], float)
    return np.multiply(np.add(A, B), np.divide(-A, 2), out=A)


def alistirma_15():
    z = np.random.random(10) * 10
    return z, np.floor(z), z.astype(int)


def alistirma_16():
    return np.linspace(0, 1, 12)[1:-1]


def alistirma_17():
    z = np.arange(10)
    return np.add.reduce(z), np.sum(z)


def alistirma_18():
    a = np.random.randint(0, 2, 5)
    b = np.random.randint(0, 2, 5)
    return np.allclose(a, b), np.array_equal(a, b)


def alistirma_19():
    z = np.arange(10)
    z.flags.writeable = False
    return z


def alistirma_20():
    z = np.random.random((10, 2))
    r = np.sqrt(z[:, 0]**2 + z[:, 1]**2)
    t = np.arctan2(z[:, 1], z[:, 0])
    return r, t


def alistirma_21():
    z = np.random.random(10)
    z[z.argmax()] = 0
    return z


def alistirma_22():
    x, y = np.meshgrid(np.linspace(0, 1, 3),
                       np.linspace(0, 1, 3))
    return x, y


def alistirma_23():
    z = np.arange(100)
    v = np.random.randint(0, 100)
    return z[np.abs(z - v).argmin()]


def alistirma_24():
    data = StringIO("1,2,3\n4,,6\n7,8,")
    z = np.genfromtxt(data, delimiter=",")
    return np.nan_to_num(z)


def alistirma_25():
    z = np.arange(9).reshape(3, 3)
    return list(np.ndenumerate(z))


def alistirma_26():
    z = np.random.random((5, 10))
    return z - z.mean(axis=1, keepdims=True)


def alistirma_27():
    z = np.random.randint(0, 10, (3, 3))
    return z[z[:, 1].argsort()]


def alistirma_28():
    z = np.random.randint(0, 3, (3, 10))
    return ~np.any(np.all(z == 0, axis=0))


# ============================================================
# ZOR SEVİYE
# ============================================================

def alistirma_29():
    Z = np.ones(10)
    I = np.random.randint(0, 10, 20)
    np.add.at(Z, I, 1)
    return Z


def alistirma_30():
    X = [1, 2, 3, 4, 5, 6]
    I = [1, 3, 9, 3, 4, 1]
    return np.bincount(I, weights=X)


def alistirma_31():
    A = np.random.random((5, 5))
    B = np.random.random((5, 5))
    return np.einsum('ij,ji->i', A, B)


def alistirma_32():
    v = np.array([1, 2, 3, 4, 5])
    z = np.zeros(len(v) + (len(v) - 1) * 3)
    z[::4] = v
    return z


def alistirma_33():
    z = np.random.random((5, 5))
    z[[0, 1]] = z[[1, 0]]
    return z


def alistirma_34():
    z = np.arange(20)
    return np.convolve(z, np.ones(3) / 3, 'valid')


def alistirma_35():
    z = np.random.permutation(10000)
    return np.partition(z, -5)[-5:]


def alistirma_36():
    return list(product([1, 2], [3, 4], [5, 6]))


def alistirma_37():
    z = np.random.randint(0, 2, (6, 3))
    return np.unique(z, axis=0)


def alistirma_38():
    x = np.random.random(100)
    m = []
    for _ in range(1000):
        s = np.random.choice(x, 100, True)
        m.append(s.mean())
    return np.percentile(m, [2.5, 97.5])


# ============================================================
# TEST
# ============================================================

def test_calistir():
    fonksiyonlar = [
        alistirma_01, alistirma_02, alistirma_03, alistirma_04,
        alistirma_05, alistirma_06, alistirma_07, alistirma_08,
        alistirma_09, alistirma_10, alistirma_11, alistirma_12,
        alistirma_13, alistirma_14, alistirma_15, alistirma_16,
        alistirma_17, alistirma_18, alistirma_19, alistirma_20,
        alistirma_21, alistirma_22, alistirma_23, alistirma_24,
        alistirma_25, alistirma_26, alistirma_27, alistirma_28,
        alistirma_29, alistirma_30, alistirma_31, alistirma_32,
        alistirma_33, alistirma_34, alistirma_35, alistirma_36,
        alistirma_37, alistirma_38
    ]

    for f in fonksiyonlar:
        print("\n---", f.__name__, "---")
        print(f())


if __name__ == "__main__":
    test_calistir()