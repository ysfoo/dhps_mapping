from pylab import *
from numpy import *
import pandas
import map_utils
from osgeo import gdal
import imp
import pickle
from scipy.stats import *


sys.path.append('/Users/jflegg/data/country borders')
import shapefile
sys.path.append('/Users/jflegg/code/common_mapping_codes')
from utils import *
sys.path.append('/Users/jflegg/code/dhps_maps_November2020')
import model
imp.reload(model)


# set path names for each marker
dhps_path = '/Users/jflegg/code/dhps_maps_November2020'
dhps437_path = '/Users/jflegg/code/dhps_maps_November2020/dhps_maps_437'
dhps540_path = '/Users/jflegg/code/dhps_maps_November2020/dhps_maps_540'
dhps581_path = '/Users/jflegg/code/dhps_maps_November2020/dhps_maps_581'
datasets = ['dhps437G_for_code_November2020_mod', 'dhps540E_for_code_November2020_mod',  'dhps581G_for_code_November2020_mod']


mypath = ''

# ================================================================================
# 540 predictions at the two points for Caroline
# ================================================================================
name_pred = 'CarolineData'
name_pred = 'AnnemiekeData'
name_pred = 'CarolineDataDec2023'
name_pred = 'AnnemiekeDataDec2023'
name_pred = 'AnnemiekeDataDec2023_ver2'
name_pred = 'AnnemiekeDataJan2024ver2'
name_pred = 'AnnemiekeDataJan2024'
name_pred = 'CarolineDataFeb2024'


data_pred = csv2rec(mypath+name_pred+'.csv')
data_pred = dict([(k,data_pred[k]) for k in data_pred.dtype.names])

# names for saving csv files 
store_names = ""
for i in range(len(data_pred['\ufeffStudy'])-1):
    store_names = store_names + "%s, "%data_pred['\ufeffStudy'][i]
store_names = store_names + "%s \n"%data_pred['\ufeffStudy'][i+1]

#  Transform from degrees to radians
data_pred['lat_radians'], data_pred['lon_radians'] = convert_coords(data_pred['Latitude'],data_pred['Longitude'], 'degrees', 'radians')
#  Get the covariates needed: 'prev'
data_mesh = np.vstack((data_pred['lon_radians'],data_pred['lat_radians'], data_pred['year'])).T
data_pred['pf'] = getCovariatesForLocations(data_mesh)

paths = [dhps437_path, dhps540_path, dhps581_path]

for path in paths:
    # load the ResistanceSampler
    file = open(path + "/Replot_dict.pck", "rb") # read mode
    Replot_dict = pickle.load(file)
    name = Replot_dict['name']
    data = Replot_dict['data']
    first_year = Replot_dict['first_year']
    thin = Replot_dict['thin']
    joint_437_540_581 = Replot_dict['joint_437_540_581']
    with_pf = Replot_dict['with_pf']
    prev_db = pm.database.hdf5.load(path+'/res_db.hdf5')
    ResistanceSampler = pm.MCMC(model.make_model(**data),db=prev_db,dbmode='a', dbcomplevel=1,dbcomplib='zlib',dbname='res_db.hdf5')

    years = data_pred['year']
    n = len(ResistanceSampler.trace('Vinv')[:])
    dplot2 = vstack([data_pred['Longitude']*pi/180., data_pred['Latitude']*pi/180., data_pred['year']]).T  
    temp = zeros([dplot2.shape[0], int(math.ceil(float(n)/thin))])
    count = 0
    # Get E[v] and over the entire posterior
    for i in range(0,n, thin):
        print(i)
        # Reset all variables to their values at frame i of the trace
        ResistanceSampler.remember(0,i)
        Msurf_temp, Vsurf_temp = pm.gp.point_eval(ResistanceSampler.S.M_obs.value,ResistanceSampler.S.C_obs.value, dplot2)
        if with_pf:
            Msurf_temp +=  ResistanceSampler.trace('beta_1')[i]*(years-1990) + ResistanceSampler.trace('beta_2')[i]*data_pred['pf']
        else:
            Msurf_temp +=  ResistanceSampler.trace('beta_1')[i]*(years-1990) 
        Vsurf_temp += 1.0/ResistanceSampler.Vinv.value    
        freq = pm.invlogit(Msurf_temp + np.random.normal(0,1)*np.sqrt(Vsurf_temp))
        temp[:,count] = freq
        count = count +1

    N = len(data_pred['year'])

    fid = open(mypath+path[-3:]+"_predictions_for_%s.csv"%name_pred, 'w')
    fid.write(store_names)
    savetxt(fid,vstack([temp[k, range(count)] for k in range(N)]).T, fmt='%.5f',delimiter = ',')
    fid.close()
    median_vec = median(temp[:, range(count)], axis = 1)
    std_dev_vec = (var(temp[:, range(count)], axis = 1))**0.5
    lower_CI = percentile(temp[:,range(count)], 2.5, axis=1)
    upper_CI = percentile(temp[:,range(count)], 97.5, axis=1)
    lower_CI2 = percentile(temp[:,range(count)], 25, axis=1)
    upper_CI2 = percentile(temp[:,range(count)], 75, axis=1)
    row_names = array(['Latitude','Longitude', 'year', 'median', 'std dev', 'lower 95 CI', 'upper 95 CI', 'lower 50 CI', 'upper 50 CI' ])[:,newaxis]
    fid = open(mypath+path[-3:]+"_predictions_for_%s_median_and_stddev.csv"%name_pred, 'w')
    fid.write(", " + store_names)
    savetxt(fid,hstack([row_names, vstack([data_pred['Latitude'].T, data_pred['Longitude'].T, data_pred['year'].T, median_vec.T, std_dev_vec.T,lower_CI,upper_CI.T,lower_CI2,upper_CI2.T])]), fmt='%s',delimiter = ',')
    fid.close()




