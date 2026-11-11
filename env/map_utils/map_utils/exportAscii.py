# Python 3 port of the raster I/O parts of map_utils/exportAscii.py
# (https://github.com/malaria-atlas-project/map_utils, Peter Gething & Anand Patil).
# Changes vs. original: Python 3 syntax; SciPy's removed `npfile` replaced by
# np.fromfile / ndarray.tofile; `True - mask` -> `~mask`; np.asscalar -> .item().
# File formats (header layout, CRLF line endings, float32 LSB data) are unchanged.
import os
import numpy as np
from .geodata_utils import grid_convert

__all__ = ['asc_to_ndarray', 'exportAscii', 'get_header', 'reexport_ascii',
           'exportAscii2', 'flt_to_ndarray', 'export_flt']


def maybe_num(s):
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def get_header(fname, path='./'):
    """
    Parses an ascii file's header to a dictionary.
    Returns it along with the number of header lines.
    """
    header = {}
    headlines = 0
    with open(os.path.join(path, fname), 'r') as f:
        while True:
            line = f.readline()
            if len(line) == 0:
                break
            clean_line = line.strip().split()
            if len(clean_line) == 0:
                break
            key = clean_line[0].strip()
            val = clean_line[-1].strip()
            if not key[0].isalpha():
                break
            val = maybe_num(val)
            if key != 'NODATA_value':
                key = key.lower()
            header[key] = val
            headlines += 1
    return header, headlines


def asc_to_ndarray(fname, path='./'):
    """
    Extracts long, lat, data from an ascii-format file.
    Data is a masked array if the header contains NODATA_value
    """
    header, headlines = get_header(fname, path)
    ncols = header['ncols']
    nrows = header['nrows']
    cellsize = header['cellsize']

    lon = header['xllcorner'] + np.arange(ncols) * cellsize
    lat = header['yllcorner'] + np.arange(nrows) * cellsize
    data = np.zeros((nrows, ncols), dtype=float)
    with open(os.path.join(path, fname), 'r') as f:
        for i in range(headlines):
            f.readline()
        for i in range(nrows):
            data[i, :] = np.array(f.readline().split(), dtype=float)

    if 'NODATA_value' in header:
        data = np.ma.masked_array(data, mask=data == header['NODATA_value'])

    return lon, lat, data


def reexport_ascii(fname, path='./'):
    """
    Useful if, for example, the generated ascii file doesn't have
    Windows returns.
    """
    header, headlines = get_header(fname, path)
    lon, lat, data = asc_to_ndarray(fname, path)
    exportAscii(data.data, fname, header, ~np.ma.getmaskarray(data))


def flt_to_ndarray(fname, path='./', chunk=None):
    "fname should have no extension; the '.hdr' and '.flt' extensions will be added automatically."
    header, headlines = get_header(fname + '.hdr', path)

    ncols = header['ncols']
    nrows = header['nrows']
    cellsize = header['cellsize']

    lon = header['xllcorner'] + np.arange(ncols) * cellsize
    lat = header['yllcorner'] + np.arange(nrows) * cellsize

    endian = '<' if header['byteorder'] == 'LSBFIRST' else '>'
    data = np.fromfile(os.path.join(path, fname) + '.flt', dtype=endian + 'f4', count=nrows * ncols)
    data = data.reshape((nrows, ncols)).astype('float32')

    if 'NODATA_value' in header:
        data = np.ma.masked_array(data, mask=data == header['NODATA_value'])

    return lon, lat, data


def export_flt(lon, lat, data, filename, view='y-x+'):
    "filename should have no extension; the '.hdr' and '.flt' extensions will be added automatically."
    data = np.ma.asarray(grid_convert(data, view, 'y-x+'))
    if data.shape != (len(lat), len(lon)):
        raise ValueError('Data is wrong shape')
    data.fill_value = np.array(-9999).astype(data.dtype).item()
    header = {'ncols': len(lon),
              'nrows': len(lat),
              'cellsize': lon[1] - lon[0],
              'xllcorner': lon.min(),
              'yllcorner': lat.min(),
              'NODATA_value': data.fill_value,
              'byteorder': 'LSBFIRST'}
    with open(filename + '.hdr', 'w', newline='') as hfile:
        for k, v in header.items():
            hfile.write('%s\t%s\r\n' % (k, v))
    np.ascontiguousarray(data.filled().astype('<f4')).tofile(filename + '.flt')


def exportAscii(arr, filename, headerDict, mask=0):
    "Exports an array and a header to ascii"
    with open(filename, 'w', newline='') as f:
        f.write('ncols\t' + str(headerDict['ncols']) + '\r\n')
        f.write('nrows\t' + str(headerDict['nrows']) + '\r\n')
        f.write('xllcorner\t' + str(headerDict['xllcorner']) + '\r\n')
        f.write('yllcorner\t' + str(headerDict['yllcorner']) + '\r\n')
        f.write('cellsize\t' + str(headerDict['cellsize']) + '\r\n')
        f.write('NODATA_value\t' + str(headerDict['NODATA_value']) + '\r\n')

        # optionally apply mask (0s/False are set to NODATA_value)
        if not isinstance(mask, int):
            if np.shape(mask) != np.shape(arr):
                print('WARNING!! mask supplied to exportAscii has wrong shape!! (mask = ' + str(np.shape(mask)) +
                      ' and array = ' + str(np.shape(arr)) + '): WILL NOT APPLY MASK!!')
            else:
                arr[np.asarray(mask) == 0] = headerDict['NODATA_value']

        for row in arr:
            f.write(' '.join(str(v) for v in row))
            f.write('\r\n')


def exportAscii2(lon, lat, data, filename, view='y-x+'):
    "Exports longitude and latitude vectors and a data masked array to ascii."
    data = np.ma.asarray(grid_convert(data, view, 'y-x+'))
    if data.shape != (len(lat), len(lon)):
        raise ValueError('Data is wrong shape')
    data.fill_value = np.array(-9999).astype(data.dtype).item()
    header = {'ncols': len(lon),
              'nrows': len(lat),
              'cellsize': lon[1] - lon[0],
              'xllcorner': lon.min(),
              'yllcorner': lat.min(),
              'NODATA_value': data.fill_value}
    exportAscii(data.filled(), filename, header, ~np.ma.getmaskarray(data))
