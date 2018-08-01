# Author: Jonathan Huggins <jhuggins@mit.edu>
# Utility code

import errno
import os
import pickle
import time
import numpy as np


def data_file_path(filename):
    """Returns the path to an internal file"""
    return os.path.abspath(os.path.join(__file__, '../data', filename))


def store_objects(_object_store_loc, **kwargs):
    create_folder_if_not_exist(_object_store_loc)
    for k, v in kwargs.items():
        with open(os.path.join(_object_store_loc, k + '.pck'), 'wb') as f:
            pickle.dump(v, f)


def restore_object(_object_store_loc, name):
    with open(os.path.join(_object_store_loc, name + '.pck'), 'rb') as f:
        return pickle.load(f, encoding='bytes')


def create_folder_if_not_exist(path):
    # create the output folder if it doesn't exist
    try:
        os.makedirs(path)
        # print('Created output folder:', path)
    except OSError as e:
        if e.errno != errno.EEXIST:
            print('Unknown error creating output directory', path)
            raise


class NumpySeed(object):
    """
    A context manager to reset the random seed by numpy.random.seed(..).
    Set the seed back at the end of the block.
    """
    def __init__(self, seed):
        self.seed = seed

    def __enter__(self):
        rstate = np.random.get_state()
        self.cur_state = rstate
        np.random.seed(self.seed)
        return self

    def __exit__(self, *args):
        np.random.set_state(self.cur_state)


def format_seconds(secs):
    if secs < 1e-3:
        t, u = secs * 1e6, 'microsec'
    elif secs < 1e0:
        t, u = secs * 1e3, 'millisec'
    elif secs < 60:
        t, u = secs, 'sec'
    elif secs < 3600:
        t, u = secs / 60, 'min'
    else:
        t, u = secs / 3600, 'hrs'
    return '%.03f %s' % (t, u)


class Timer(object):
    def __init__(self, descr=None):
        self.description = descr

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.end = time.time()
        self.interval = self.end - self.start
        if self.description is not None:
            time_str = format_seconds(self.interval)
            print('%s took %s to run' % (self.description, time_str))
