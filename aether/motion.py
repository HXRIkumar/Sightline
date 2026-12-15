"""Estimate camera translation on thumbnails before measuring residual motion."""
import numpy as np

SIZE = (384,216)


class CameraMotion:
    def __init__(self, grid):
        self.grid = grid
        self.previous = None
        self.spectrum = None
        self.window = np.outer(np.hanning(SIZE[1]), np.hanning(SIZE[0])).astype(np.float32)

    @staticmethod
    def shift(previous, current):
        power = current * previous.conj()
        power /= np.maximum(np.abs(power), 1e-6)
        correlation = np.fft.irfft2(power, s=SIZE[::-1], axes=(0,1))
        y,x = np.unravel_index(correlation.argmax(), correlation.shape)
        if correlation[y,x] < .05:
            return (0.,0.)

        def interpolate(line, peak):
            left, mid, right = line[peak-1],line[peak],line[(peak+1) % len(line)]
            curvature = 2*mid-left-right
            delta = .5*(right-left)/curvature if curvature > 1e-8 else 0
            return float((peak+len(line)//2) % len(line)-len(line)//2 + delta)

        dx,dy = interpolate(correlation[y],x), interpolate(correlation[:,x],y)
        if abs(dx) > SIZE[0]*.125 or abs(dy) > SIZE[1]*.125:
            return (0.,0.)
        return dx,dy

    def measure(self, gray):
        if gray.shape != self.window.shape:
            raise ValueError("Unexpected motion thumbnail dimensions")
        current = gray.astype(np.float32)
        spectrum = np.fft.rfft2((current-current.mean())*self.window)
        shift = (0.,0.)
        motion = np.zeros(len(self.grid.tiles))
        if self.previous is not None:
            dx,dy = self.shift(self.spectrum, spectrum)
            shift = (dx*self.grid.width/SIZE[0], dy*self.grid.height/SIZE[1])
            x,y = round(dx),round(dy)
            aligned = np.roll(self.previous, (y,x), axis=(0,1))
            delta = current - aligned
            delta = np.abs(delta-np.median(delta))
            if x:
                delta[:, :x if x > 0 else 0] = 0
                if x < 0:
                    delta[:, x:] = 0
            if y:
                delta[:y if y > 0 else 0] = 0
                if y < 0:
                    delta[y:] = 0
            rows,cols = self.grid.rows,self.grid.cols
            motion = delta.reshape(rows,SIZE[1]//rows,cols,SIZE[0]//cols).mean(axis=(1,3))
            motion = np.clip(motion.ravel()/22, 0, 1)
        self.previous, self.spectrum = current, spectrum
        return shift, motion
