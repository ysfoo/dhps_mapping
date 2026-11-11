# Python 3 port of map_utils/top_raster.py
# (https://github.com/malaria-atlas-project/map_utils, Peter Gething & Anand Patil).
# Changes vs. original: Python 3 syntax; PyTables 3 API; CRU 'rdc'/'RDC.zip'
# formats are not ported (raise NotImplementedError).
import os
import numpy as np
import tables as tb
from .geodata_utils import grid_convert
from .exportAscii import asc_to_ndarray, flt_to_ndarray, exportAscii2, export_flt

__all__ = ['import_raster', 'export_raster']


def import_raster(name, path, type=None):
    "Always returns rasters in the 'y-x+' view."
    known_types = ['asc', 'hdf5', 'flt', 'RDC.zip', 'rdc']
    if type is None:
        for type in known_types:
            if name + '.' + type in os.listdir(path):
                return import_raster(name, path, type=type)
        raise OSError('No file named %s found in %s.' % (' or '.join([name + '.' + t for t in known_types]), path))
    elif type == 'asc':
        lon, lat, data = asc_to_ndarray(name + '.asc', path=path)
    elif type == 'hdf5':
        with tb.open_file(os.path.join(path, name + '.hdf5')) as hf:
            lon = hf.root.lon[:]
            lat = hf.root.lat[:]
            view = hf.root.data.attrs.view
            if isinstance(view, bytes):
                view = view.decode()
            data = grid_convert(np.ma.masked_array(hf.root.data[:], mask=hf.root.mask[:]), view, 'y-x+')
    elif type == 'flt':
        lon, lat, data = flt_to_ndarray(name, path=path)
    elif type in ('rdc', 'RDC.zip'):
        raise NotImplementedError('CRU raster formats were not ported to Python 3')
    return np.sort(lon), np.sort(lat), data, type


def export_raster(lon, lat, data, name, path, type, view='y-x+'):
    lon = np.sort(lon)
    lat = np.sort(lat)
    if type == 'asc':
        exportAscii2(lon, lat, data, os.path.join(path, name + '.asc'), view)
    elif type == 'hdf5':
        data = np.ma.asarray(data)
        filters = tb.Filters(complib='zlib', complevel=1)
        with tb.open_file(os.path.join(path, name + '.hdf5'), 'w') as hf:
            hf.create_array('/', 'lon', lon)
            hf.create_array('/', 'lat', lat)
            hf.create_carray('/', 'data', shape=data.shape, atom=tb.FloatAtom(), filters=filters)
            hf.create_carray('/', 'mask', shape=data.shape, atom=tb.BoolAtom(), filters=filters)
            hf.root.data[:] = data.data
            hf.root.mask[:] = np.ma.getmaskarray(data)
            hf.root.data.attrs.view = view
    elif type == 'flt':
        export_flt(lon, lat, data, os.path.join(path, name), view)
    else:
        raise NotImplementedError('Do not know how to export raster type %s' % type)
