#1. **Define uncertain inputs:** for instance two variables, normal and poisson: $X\sim N(\mu_x,\sigma_x)$ and $Y\sim P(\lambda_y)$
#2. **Define a function to propagate the inputs through:** for instance $f(x,y) = x \cdot e^{-y}$
#3. **Draw a lot of random input values:** $(x_1, y_1), (x_2, y_2), \cdots,(x_n,y_n)$
#4. **Compute the function for each input:** get the sampled distribution $f_1, f_2, \cdots, f_n$
from functools import partial
import numpy as np

#Class used for generating sampling distributions, allows for custom generators
class DataDistribution():
    def __init__(self, type: str, generator: callable = None):
        self.type = type
        self.generator = generator

    def generate(self, size):
        return(self.generator(size = size))

# Converts inputs of the form ["Type", data] to a DataDistribution Class
def DataConverter(data, generator: callable) -> DataDistribution:
    if isinstance(data, (int,float)):
        return DataDistribution("constant", lambda size, value=data: np.full(size, value))
    match data[0]:
        case "constant":
            return DataDistribution(data[0], lambda size, value=data[1]: np.full(size, value))
        case "normal":
            generator = partial(generator.normal, loc = data[1], scale=data[2])
            return DataDistribution(data[0], generator)
        case "poisson":
            generator = partial(generator.poisson, lam = data[1])
            return DataDistribution(data[0], generator)
        case "distribution":
            generator = partial(generator.choice, a = data[1])
            return DataDistribution(data[0], generator)
        case _:
            if type(data[0]) == float:
                generator = lambda n: [data[0]] * n 
                return DataDistribution("constant", generator)
            raise ValueError("Unknown ditribution type")

#Monte Carlo propagation
def Propagate(func: callable, datax: DataDistribution | tuple, datay: DataDistribution | tuple, generator: np.random.Generator | None = None, n_samples: int = 10000) -> tuple[float, float, float]:
    '''Propagate uncertainty from two input variables through a function via Monte Carlo sampling.
    
    Parameters
    ----------
    func : callable
        Function taking two array-like inputs ``(x_samples, y_samples)``
        and returning evaluated output values.
    datax : DataDistribution or tuple
        Distribution specification or ``DataDistribution`` instance for the first
        input variable ``x_samples``.
    datay : DataDistribution or tuple
        Distribution specification or ``DataDistribution`` instance for the second
        input variable ``y_samples``.
    generator : np.random.Generator or None, optional
        NumPy random generator instance used when converting input to DataDistribution.
        If ``None``, a default generator is created with ``np.random.default_rng()``.
    n_samples : int, optional
        Number of draws to generate for each input variable.
        Defaults to ``10000``.
    
    Returns
    -------
    f_mean : float
        Sample mean of the propagated output values
    f_std : float
        Sample standard deviation of the propagated output values
    mean_error : float
        Standard error of ``f_mean``, computed as ``np.std(f_samples) / np.sqrt(n_samples)``.
    Examples
    --------
    >>> generator = np.random.default_rng(42)
    >>> mean, std, err = Propagate(
    ...     lambda x, y: x**y,
    ...     ("normal", 0.0, 1.0),
    ...     ("poisson", 1.0),
    ...     generator=generator,
    ...     n_samples=10000,
    ... )
    '''
    if generator is None:
        generator = np.random.default_rng()
    if not isinstance(datax,DataDistribution):
        datax = DataConverter(datax, generator)
    if not isinstance(datay,DataDistribution):
        datay = DataConverter(datay, generator)

    x_samples = datax.generate(n_samples)
    y_samples = datay.generate(n_samples)
    f_samples = func(x_samples, y_samples)

    f_mean = np.mean(f_samples)
    f_std = np.std(f_samples)
    mean_error = np.std(f_samples) / np.sqrt(n_samples)
    return (f_mean, f_std, mean_error)