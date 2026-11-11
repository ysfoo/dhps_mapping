from numpy import *
from numpy import ma
import numpy as np
import warnings

__all__ = ['display_surface', 'interp_geodata', 'cylindrical_area_correction', 'cylindrical_pixel_area', 'validate_format_str', 'grid_convert','get_rectangular_subset','patch_rectangular_subset','lonlat_to_meshgrid']

def validate_format_str(st):
    for i in [0,2]:
        if not st[i] in ['x','y']:
            raise ValueError('Directions must be x or y')
    for j in [1,3]:
        if not st[j] in ['-', '+']:
            raise ValueError('Orders must be + or -')
            
    if st[0]==st[2]:
        raise ValueError('Directions must be different')
    
def grid_convert(g, frm, to, validate=False):
    """Converts a grid to a new layout.
      - g : 2d array
      - frm : format string
      - to : format string

      Example format strings:
        - x+y+ (the way Anand does it) means that 
            - g[i+1,j] is west of g[i,j]
            - g[i,j+1] is north of g[i,j]
        - y-x+ (map view) means that 
            - g[i+1,j] is south of g[i,j]
            - g[i,j+1] is west of g[i,j]"""

    # Validate format strings
    if validate:
        for st in [frm, to]:
            validate_format_str(st)

    # Transpose if necessary
    if not frm[0]==to[0]:
        g = np.transpose(g,axes=[1,0]+list(range(2,len(g.shape))))

    first_dir = to[1]
    if not first_dir == frm[frm.find(to[0])+1]:
        # print 'First mismatch'
        g=g[::-1,:]

    sec_dir = to[3]
    if not sec_dir == frm[frm.find(to[2])+1]:
        # print 'Second mismatch'
        g=g[:,::-1]

    # print first_dir, sec_dir
    return g

def lonlat_to_meshgrid(lon, lat, type='y+x+'):
    """
    Returns a matrix of longitudes dstacked with a matrix of latitudes,
    laid out in the requested view.
    """
    X = np.dstack(np.meshgrid(lon,lat))
    return grid_convert(X,'y+x+',type)

def display_surface(lon, lat, data):
    """Displays CRU data on a map."""
    from mpl_toolkits.basemap import Basemap
    m = Basemap(projection='cyl',
            llcrnrlon = lon.min(), 
            llcrnrlat = lat.min(),
            urcrnrlon = lon.max(),
            urcrnrlat = lat.max(),
            resolution = 'l')
    lon, lat = meshgrid(lon, lat)  # requires basemap (not installed by default)
    m.contourf(lon, lat, data, 30)
    
    return m
    
def cylindrical_area_correction(lon, lat):
    "For small pixels on a regular cylindrical grid, multiply the area by this."
    return cos(lat*pi/180.)
    
def cylindrical_pixel_area(llclon, llclat, urclon, urclat):
    "Returns the area of a pixel with given corners in km^2."
    return 6378.1**2*(sin(urclat*pi/180.)-sin(llclat*pi/180.))*(urclon-llclon)*pi/180.


def _basemap_interp(datain, xin, yin, xout, yout, checkbounds=False, masked=False, order=1):
    """Vendored copy of mpl_toolkits.basemap.interp (basemap is MIT-licensed),
    so that interp_geodata does not require basemap. See basemap docs."""
    xout = np.asarray(xout); yout = np.asarray(yout)
    if xin[-1]-xin[0] < 0 or yin[-1]-yin[0] < 0:
        raise ValueError('xin and yin must be increasing!')
    if xout.shape != yout.shape:
        raise ValueError('xout and yout must have same shape!')
    if checkbounds:
        if xout.min() < xin.min() or xout.max() > xin.max() or \
           yout.min() < yin.min() or yout.max() > yin.max():
            raise ValueError('yout or xout outside range of yin or xin')
    delx = xin[1:]-xin[0:-1]
    dely = yin[1:]-yin[0:-1]
    if max(delx)-min(delx) < 1.e-4 and max(dely)-min(dely) < 1.e-4:
        xcoords = (len(xin)-1)*(xout-xin[0])/(xin[-1]-xin[0])
        ycoords = (len(yin)-1)*(yout-yin[0])/(yin[-1]-yin[0])
    else:
        xoutflat = xout.flatten(); youtflat = yout.flatten()
        ix = (np.searchsorted(xin,xoutflat)-1).tolist()
        iy = (np.searchsorted(yin,youtflat)-1).tolist()
        xoutflat = xoutflat.tolist(); xin = xin.tolist()
        youtflat = youtflat.tolist(); yin = yin.tolist()
        xcoords = []; ycoords = []
        for n,i in enumerate(ix):
            if i < 0:
                xcoords.append(-1)
            elif i >= len(xin)-1:
                xcoords.append(len(xin))
            else:
                xcoords.append(float(i)+(xoutflat[n]-xin[i])/(xin[i+1]-xin[i]))
        for m,j in enumerate(iy):
            if j < 0:
                ycoords.append(-1)
            elif j >= len(yin)-1:
                ycoords.append(len(yin))
            else:
                ycoords.append(float(j)+(youtflat[m]-yin[j])/(yin[j+1]-yin[j]))
        xcoords = np.reshape(xcoords,xout.shape)
        ycoords = np.reshape(ycoords,yout.shape)
    if masked:
        xmask = np.logical_or(np.less(xcoords,0),np.greater(xcoords,len(xin)-1))
        ymask = np.logical_or(np.less(ycoords,0),np.greater(ycoords,len(yin)-1))
        xymask = np.logical_or(xmask,ymask)
    xcoords = np.clip(xcoords,0,len(xin)-1)
    ycoords = np.clip(ycoords,0,len(yin)-1)
    if order == 1:
        xi = xcoords.astype(np.int32)
        yi = ycoords.astype(np.int32)
        xip1 = np.clip(xi+1,0,len(xin)-1)
        yip1 = np.clip(yi+1,0,len(yin)-1)
        delx = xcoords-xi.astype(np.float32)
        dely = ycoords-yi.astype(np.float32)
        dataout = (1.-delx)*(1.-dely)*datain[yi,xi] + \
                  delx*dely*datain[yip1,xip1] + \
                  (1.-delx)*dely*datain[yip1,xi] + \
                  delx*(1.-dely)*datain[yi,xip1]
    elif order == 0:
        xcoordsi = np.around(xcoords).astype(np.int32)
        ycoordsi = np.around(ycoords).astype(np.int32)
        dataout = datain[ycoordsi,xcoordsi]
    elif order == 3:
        from scipy.ndimage import map_coordinates
        dataout = map_coordinates(datain,[ycoords,xcoords],order=3,mode='nearest')
    else:
        raise ValueError('order keyword must be 0, 1 or 3')
    if masked and isinstance(masked,bool):
        dataout = ma.masked_array(dataout)
        dataout = ma.masked_array(dataout, mask=ma.mask_or(ma.getmask(dataout), xymask))
    elif masked and np.isscalar(masked):
        dataout = np.where(xymask,masked,dataout)
    return dataout

def interp_geodata(lon_old, lat_old, data, lon_new, lat_new, mask=None, chunk=None, view='y-x+', order=1, nan_handler=None):
    """
    Takes gridded data, interpolates it to a non-grid point set.
    """
    def chunker(v,i,chunk):
        return v[i*chunk:(i+1)*chunk]
        
    lat_argmins = np.array([np.argmin(np.abs(ln-lat_old)) for ln in lat_new])
    lon_argmins = np.array([np.argmin(np.abs(ln-lon_old)) for ln in lon_new])

    if view[0]=='y':
        lat_index = 0
        lon_index = 1
        lat_dir = int(view[1]+'1')
        lon_dir = int(view[3]+'1')
    else:
        lat_index = 1
        lon_index = 0
        lat_dir = int(view[3]+'1')
        lon_dir = int(view[1]+'1')

    N_new = len(lon_new)
    out_vals = zeros(N_new, dtype=float)

    if chunk is None:
        data = data[:]
        if mask is not None:
            data = ma.MaskedArray(data, mask)
        dconv = grid_convert(data,view,'y+x+')        
        for i in range(N_new):
            out_vals[i] = _basemap_interp(dconv,lon_old,lat_old,lon_new[i:i+1],lat_new[i:i+1],order=order)
    
        if nan_handler is not None:
            where_nan = np.where(np.isnan(out_vals))
            out_vals[where_nan] = nan_handler(lon_old, lat_old, dconv, lon_new[where_nan], lat_new[where_nan], order)
    
        
    else:
        where_inlon = [np.where((lon_argmins>=ic*chunk[lon_index])*(lon_argmins<(ic+1)*chunk[lon_index]))[0] for ic in range(len(lon_old)//chunk[lon_index])]
        where_inlat = [np.where((lat_argmins>=jc*chunk[lat_index])*(lat_argmins<(jc+1)*chunk[lat_index]))[0] for jc in range(len(lat_old)//chunk[lat_index])]
        
        # Always iterate forward in longitude and latitude.
        for ic in range(data.shape[lon_index]//chunk[lon_index]):
            for jc in range(data.shape[lat_index]//chunk[lat_index]):

                # Who is in this chunk?
                where_inchunk = intersect1d(where_inlon[ic],where_inlat[jc])
                if len(where_inchunk) > 0:

                    # Which slice in latitude? 
                    if lat_dir == 1:
                        lat_slice = slice(jc*chunk[lat_index],(jc+1)*chunk[lat_index],None)
                    else:
                        lat_slice = slice(len(lat_old)-(jc+1)*chunk[lat_index],len(lat_old)-jc*chunk[lat_index],None)

                    # Which slice in longitude?
                    if lon_dir == 1:
                        lon_slice = slice(ic*chunk[lon_index],(ic+1)*chunk[lon_index],None)
                    else:
                        lon_slice = slice(len(lon_old)-(ic+1)*chunk[lon_index],len(lon_old)-ic*chunk[lon_index],None)

                    # Combine longitude and latitude slices in correct order
                    dslice = [None,None]
                    dslice[lat_index] = lat_slice
                    dslice[lon_index] = lon_slice
                    dslice = tuple(dslice)

                    dchunk = data[dslice]
                    if mask is not None:
                        mchunk = mask[dslice]
                        dchunk = ma.MaskedArray(dchunk, mchunk)

                    latchunk = chunker(lat_old,jc,chunk[lat_index])                
                    lonchunk = chunker(lon_old,ic,chunk[lon_index])

                    dchunk_conv = grid_convert(dchunk,view,'y+x+')

                    # for index in where_inchunk:
                    out_vals[where_inchunk] = _basemap_interp(dchunk_conv, lonchunk, latchunk, lon_new[where_inchunk], lat_new[where_inchunk], order=order)
                    
                    if nan_handler is not None:
                        where_nan = np.where(np.isnan(out_vals[where_inchunk]))
                        out_vals[where_inchunk][where_nan] = nan_handler(lonchunk, latchunk, dchunk_conv, lon_new[where_inchunk][where_nan], lat_new[where_inchunk][where_nan], order)                

    return out_vals
                

def get_rectangular_subset(lon,lat,data,view,xmin,xmax,ymin,ymax,buffer=0):
    imin = np.argmin(np.abs(lon-xmin))
    imax = np.argmin(np.abs(lon-xmax))
    jmin = np.argmin(np.abs(lat-ymin))
    jmax = np.argmin(np.abs(lat-ymax))

    return lon[imin-buffer:imax+1+buffer], lat[jmin-buffer:jmax+1+buffer], grid_convert(grid_convert(data,view,'x+y+')[imin-buffer:imax+1+buffer,jmin-buffer:jmax+1+buffer],'x+y+',view)        

def patch_rectangular_subset(lon,lat,data,view,xmin,xmax,ymin,ymax,patch):
    imin = np.argmin(np.abs(lon-xmin))
    imax = np.argmin(np.abs(lon-xmax))
    jmin = np.argmin(np.abs(lat-ymin))
    jmax = np.argmin(np.abs(lat-ymax))
    
    new_data = grid_convert(data,view,'x+y+')
    new_data[imin:imax+1,jmin:jmax+1]=grid_convert(patch,view,'x+y+')
    
    return grid_convert(new_data,'x+y+',view)