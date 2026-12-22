import numpy as np
import xarray as xr
import os
# from mpas_tools.mesh.mask import compute_mpas_region_masks
# from geometric_features import read_feature_collection
# import geojson
# import json
from xgcm import Grid
import shapely
from shapely.geometry import Polygon, Point, LineString
from shapely.ops import split, unary_union

print("Shapely imported successfully:", shapely.__version__)
print("Shapely module location:", shapely.__file__)

## 12/3/26 Use shapely to find transects

# ***************************************************************************************

# --------- HELPER FUNCTIONS --------------
def add_grid_info_coords(mesh,ds):
    """ Add grid information from mesh to simulation dataset """
    for c in mesh.data_vars:
        if "Time" not in mesh[c].dims:
            ds = ds.assign_coords({c: mesh[c]})
    return ds


def n_to_xr_idx(n):
    """Convert from 1-indexed mesh ID to 0-indexed Python index"""
    return n-1

def xr_to_n_idx(xr):
    """Convert from 0-indexed Python index to 1-indexed mesh ID"""
    return xr+1

def xr_inside_mask_info(ds,mask):
    """
    Find xr indices of the cells, edges, and vertices in a defined mask.
    This includes the edges and vertices on the border of the mask.

    Parameters
    ----------
    ds: xarray.core.dataset.Dataset
        Contains information about ocean model grid coordinates.
        
    mask: xarray.core.dataset.Dataset
        Contains RegionCellMasks created from mpas_tools compute_mpas_region_masks

    Returns 
    -------
    xr_cells_inside: numpy.ndarray
        xr indices of the cells inside the mask
        
    xr_edges_inside: numpy.ndarray
        xr indices of the edges inside the mask

    xr_vertices_inside: numpy.ndarray
        xr indices of the vertices inside the mask
    """
    # STEP 1: Select all of the cells inside the mask
    # create mask of cells so that whole cells are included in the mask
    # cellmask = mask.regionCellMasks.isel(nRegions=0).astype(bool)
    cellmask = mask.astype(bool)
    
    # --------- GET CELLS IN XR COORDINATES --------------
    # apply the mask to the ds 
    # this returns cells in the xr coordinate
    xr_cells_inside = np.int32(ds.nCells.where(cellmask,drop=True))
    
    # --------- GET VERTICES IN XR COORDINATES --------------
    
    # we also need all the vertices associated with the cells_inside masked dataset
    # this returns vertices in the n coordinate
    n_vertices_inside = ds.verticesOnCell.isel(nCells=xr_cells_inside)
    
    # we want the vertices in the xr coordinate
    xr_vertices_inside_raw = n_to_xr_idx(n_vertices_inside)
    
    # remove repeat vertex values, remove -1 values (these were originally 0s and represented "blank" array spaces where there were fewer than 7 vertices
    xr_vertices_inside = np.delete(np.unique(xr_vertices_inside_raw), np.unique(xr_vertices_inside_raw)==-1)
    
    # --------- GET EDGES IN XR COORDINATES --------------
    
    # we also need all the edges associated with the cells_inside masked dataset
    # this returns edges in the n coordinate
    n_edges_inside = ds.edgesOnCell.isel(nCells=xr_cells_inside)
    
    # we want  the edges in the xr coordinate
    xr_edges_inside_raw = n_to_xr_idx(n_edges_inside)
    
    # remove repeat edge values, remove -1 values (these were originally 0s and represented "blank" array spaces where there were fewer than 7 edges
    xr_edges_inside = np.delete(np.unique(xr_edges_inside_raw), np.unique(xr_edges_inside_raw)==-1)

    return xr_cells_inside, xr_edges_inside, xr_vertices_inside

def distance_on_unit_sphere(lon1, lat1, lon2, lat2, R=6.371e6, method="vincenty"):
    """
    Calculate geodesic arc distance between points (lon1, lat1) and (lon2, lat2).

    PARAMETERS:
    -----------
        lon1 : float
            Start longitude(s), in degrees
        lat1 : float
            Start latitude(s), in degrees
        lon2 : float
            End longitude(s), in degrees
        lat2 : float
            End latitude(s), in degrees
        R : float
            Radius of sphere. Default: 6.371e6 (realistic Earth value). Set to 1 for
            arc distance in radius.
        method : str
            Name of method. Supported methods: ["vincenty", "haversine", "law of cosines"].
            Default: "vincenty", which is the most robust. Note, however, that it still can result in
            vanishingly small (but crucially non-zero) errors; such as that the distance between (0., 0.)
            and (360., 0.) is 1.e-16 meters when it should be identically zero.

    RETURNS:
    --------

    dist : float
        Geodesic distance between points (lon1, lat1) and (lon2, lat2).
    """
    
    phi1 = np.deg2rad(lat1)
    phi2 = np.deg2rad(lat2)
    dphi = np.abs(phi2-phi1)
    
    lam1 = np.deg2rad(lon1)
    lam2 = np.deg2rad(lon2)
    dlam = np.abs(lam2-lam1)
    
    if method=="vincenty":
        numerator = np.sqrt(
            (np.cos(phi2)*np.sin(dlam))**2 +
            (np.cos(phi1)*np.sin(phi2) - np.sin(phi1)*np.cos(phi2)*np.cos(dlam))**2
        )
        denominator = np.sin(phi1)*np.sin(phi2) + np.cos(phi1)*np.cos(phi2)*np.cos(dlam)
        arc = np.arctan2(numerator, denominator)
        
    elif method=="haversine":
        arc = 2*np.arcsin(np.sqrt(
            np.sin(dphi/2.)**2 + (1. - np.sin(dphi/2.)**2 - np.sin((phi1+phi2)/2.)**2)*np.sin(dlam/2.)**2
        ))
    
        
    elif method=="law of cosines":
        arc = np.arccos(
            np.sin(phi1)*np.sin(phi2) + np.cos(phi1)*np.cos(phi2)*np.cos(dlam)
        )

    return R * arc

# ***************************************************************************************

# --------- FUNCTIONS TO GET TRANSECT EDGES AND VERTICES FROM A MASK --------------

def find_transect_edges_and_vertices(ds,mask):
    """
    Find vertices and edges that are on the edge of a mask (aka part of the transect). Remove repeated vertices by creating a condition s.t. only edges bordering cells inside the mask are included.
    
    Parameters
    ----------
    ds: xarray.core.dataset.Dataset
        Contains information about ocean model grid coordinates.
    
    mask: xarray.core.dataset.Dataset
        Contains RegionCellMasks created from mpas_tools compute_mpas_region_masks

    Returns
    -------
    xr_mask_transect_edges: numpy.ndarray
        Unsorted array of edge xr_indices defining the transect

    xr_mask_transect_vertices: numpy.ndarray
        Unsorted array of vertex xr_indices defining the transect
    """
    # collect all cells, vertices, and edges in the mask
    xr_cells_inside, xr_edges_inside, xr_vertices_inside = xr_inside_mask_info(ds,mask)
    
    
    # ----- MASK EDGES ON LAND -----
    # find edges where one of the cells on edge is land
    all_edgesOnLand_TWO0 = ds.nEdges.where(np.isin(ds.cellsOnEdge.isel(TWO=0),0))
    all_edgesOnLand_TWO1 = ds.nEdges.where(np.isin(ds.cellsOnEdge.isel(TWO=1),0))
    all_edgesOnLand = np.union1d(all_edgesOnLand_TWO0, all_edgesOnLand_TWO1)
    
    # then get all the edges inside the mask
    # xr_edges_inside
    
    # take the intersection of edges inside the mask and all edges on land
    # give mask edges on land
    mask_edgesOnLand = np.intersect1d(xr_edges_inside, all_edgesOnLand)
    
    # ----- MASK EDGES ON OPEN OCEAN -----
    # identify cells NOT in the mask
    xr_cells_outside = ds.nCells[~np.isin(ds.nCells, xr_cells_inside)]
    n_cells_outside = xr_to_n_idx(xr_cells_outside)
    
    n_cells_inside = xr_to_n_idx(xr_cells_inside)
    
    # condition where one of the cells is inside the mask and the other is outside the mask
    # this gives cells on the border of the mask
    
    condition = (np.isin(ds.cellsOnEdge.isel(TWO=0),n_cells_outside)) & (np.isin(ds.cellsOnEdge.isel(TWO=1),n_cells_inside)) | \
            (np.isin(ds.cellsOnEdge.isel(TWO=0),n_cells_inside)) & (np.isin(ds.cellsOnEdge.isel(TWO=1), n_cells_outside))
    
    all_edgesOnMask = ds.nEdges.where(condition)
    
    # take the intersection of edges that border the mask and the edges inside the mask 
    # (this prevents edges on the border outside of the mask from being counted)
    mask_edgesOnOcean = np.intersect1d(xr_edges_inside, all_edgesOnMask)
    
    # combine the edges on land in the mask with the edges of the mask in the open ocean
    xr_mask_transect_edges = np.union1d(mask_edgesOnLand, mask_edgesOnOcean)
    
    # ----------- FIND ALL VERTICES ON EDGES -----------
    n_mask_transect_vertices = ds.verticesOnEdge.isel(nEdges = np.int32(xr_mask_transect_edges))
    xr_mask_transect_vertices = np.unique(n_to_xr_idx(n_mask_transect_vertices))

    return np.int32(xr_mask_transect_edges), np.int32(xr_mask_transect_vertices)


def sorted_transect_edges_and_vertices(ds, xr_mask_transect_edges, xr_mask_transect_vertices):
    """
    Given transect edges and vertices, sort them to be in consecutive order.
    This function is used when transects are created from a mask.
    Includes edges and vertices that border land.
    Called in the find_and_sort_transect_edges_and_vertices function.
    
    Parameters
    ----------
    ds: xarray.core.dataset.Dataset
        Contains information about ocean model grid coordinates.
        
    xr_mask_transect_edges: numpy.ndarray
        xr indices of the edges of that define a transect
    
    xr_mask-transect_vertices: numpy.ndarray
        xr indices of the vertices on the edges the define a transect
    
    Returns
    -------
    np.int32(next_edges): numpy.ndarray
        xr indices of the edges that define a transect now sorted to be in consecutive order
    
    np.int32(next_vertices): numpy.ndarray
        xr indices of the edges that define a transect now sorted to be in consecutive order
    """
    
    # ----------- SORT THE EDGES IN XR_MASK_EDGES -----------
    xr_startEdge = np.int32(xr_mask_transect_edges[0])
    n_startVertex = ds.verticesOnEdge.isel(nEdges=xr_startEdge)[0]
    xr_startVertex = n_to_xr_idx(n_startVertex)
    
    remaining_edges = xr_mask_transect_edges[~np.isin(xr_mask_transect_edges, xr_startEdge)]
    remaining_vertices = xr_mask_transect_vertices[~np.isin(xr_mask_transect_vertices, xr_startVertex)]
    
    next_edges = np.array([xr_startEdge])
    next_vertices = np.array([xr_startVertex])
    counter = 0
    
    while len(remaining_edges)>0:
    # while counter < 1047:
        # from the start vertex, find the edge attached to it s.t. the edge is also part of xr_mask_edges
        n_edgesOnStartVertex = ds.edgesOnVertex.isel(nVertices = xr_startVertex)
        xr_edgesOnStartVertex = n_to_xr_idx(n_edgesOnStartVertex)
        
        xr_nextEdge = np.intersect1d(xr_edgesOnStartVertex, remaining_edges)
        if xr_nextEdge.size==0 and len(remaining_edges)==0:
            break
        if xr_nextEdge.size==0 and len(remaining_edges)>0:
            print('switching transects at ', counter+1)
            # find the closest vertex in remaining_vertices
            
            current_vertex_lon = np.rad2deg(ds.lonVertex.isel(nVertices = xr_startVertex)).values
            current_vertex_lat = np.rad2deg(ds.latVertex.isel(nVertices = xr_startVertex)).values
        
            remaining_vertices_lons = np.rad2deg(ds.lonVertex.isel(nVertices = remaining_vertices))
            remaining_vertices_lats = np.rad2deg(ds.latVertex.isel(nVertices = remaining_vertices))
            distances_from_current_vertex = distance_on_unit_sphere(remaining_vertices_lons, remaining_vertices_lats, current_vertex_lon, current_vertex_lat)
            min_distance_idx = distances_from_current_vertex.argmin()
            # xr_nextVertex = distances_from_current_vertex.isel(nVertices = [min_distance_idx]).nVertices.values
            xr_nextVertex = n_to_xr_idx(np.int32(distances_from_current_vertex[min_distance_idx].VertexID))
            # xr_nextVertex = np.int32(distances_from_current_vertex.nVertices.isel(nVertices = min_distance_idx).values)
    
            # find the edges that are on this vertex
            xr_nextEdges = n_to_xr_idx(ds.edgesOnVertex.isel(nVertices = xr_nextVertex))
    
            # find the edges that are remaining
            xr_nextEdgesOnTransect = np.intersect1d(xr_nextEdges, remaining_edges)
    
            if len(xr_nextEdgesOnTransect) == 0:
                xr_nextEdge = xr_nextEdgesOnTransect
            else:
                xr_nextEdge = xr_nextEdgesOnTransect[0]
    
            # update arrays
            next_edges = np.append(next_edges, xr_nextEdge)
            next_vertices = np.append(next_vertices, xr_nextVertex)
            remaining_edges = remaining_edges[remaining_edges != xr_nextEdge]
            remaining_vertices = remaining_vertices[remaining_vertices!= xr_nextVertex]
            xr_startVertex = xr_nextVertex
            counter += 1
            
        else:
        
            # get the vertex that is not the previous vertex
            n_nextVertices = ds.verticesOnEdge.isel(nEdges = np.int32(xr_nextEdge))
            xr_nextVertices_raw = n_to_xr_idx(n_nextVertices)
            xr_nextVertices = np.int32(xr_nextVertices_raw)
            
            xr_nextVertex_raw = xr_nextVertices[np.isin(xr_nextVertices, remaining_vertices)]
            xr_nextVertex = np.int32(xr_nextVertex_raw) 
            
        
            # stop if the next identified edge is not in the remaining edges (this means the rest of the remaining edges 
            # are islands or closed loops  
            # update arrays
            next_edges = np.append(next_edges, xr_nextEdge)
            next_vertices = np.append(next_vertices, xr_nextVertex)
            remaining_edges = remaining_edges[remaining_edges != xr_nextEdge]
            remaining_vertices = remaining_vertices[remaining_vertices != xr_nextVertex]
            xr_startVertex = xr_nextVertex
            counter +=1

    # add the start vertex (which was used twice as the start and end) onto the end as well
    # I actually don't understand why we would do this
    # next_vertices = np.append(next_vertices,n_to_xr_idx(n_startVertex)) 
    # next_edges = np.append(next_edges, np.int32(xr_mask_transect_edges[0]))
    
    return np.int32(next_edges), np.int32(next_vertices)
    
    
def find_and_sort_transect_edges_and_vertices(ds,mask):
    """
    Find vertices and edges that are on the edge of a mask (aka part of the transect). Then sort them to be in consecutive order.
    Calls the sorted_transect_edges_and_vertices function.
    
    Parameters
    ----------
    ds: xarray.core.dataset.Dataset
        Contains information about ocean model grid coordinates.
    
    mask: xarray.core.dataset.Dataset
        Contains RegionCellMasks created from mpas_tools compute_mpas_region_masks
    
    Returns
    -------
    next_edges: numpy.ndarray
        xr indices of the edges that define a transect now sorted to be in consecutive order
    
    next_vertices: numpy.ndarray
        xr indices of the edges that define a transect now sorted to be in consecutive order    
    """
    xr_mask_transect_edges, xr_mask_transect_vertices = find_transect_edges_and_vertices(ds,mask)
    ### print(xr_mask_transect_edges)
    
    next_edges, next_vertices = sorted_transect_edges_and_vertices(ds, xr_mask_transect_edges, xr_mask_transect_vertices)

    return next_edges, next_vertices


# ***************************************************************************************
# --------- FUNCTIONS TO CREATE A MASK FROM TARGET LATS/LONS WITH SHAPELY --------------
def descriptor_180_to_lonInput(lonInput_180):
    """
    Convert longitudes from the descriptor_180 (plot is actually centered at AM of -180/180) 
    But the tickmarks don't match that value. It will say 0 deg instead.
    So if we want to create a mask, and we are visually choosing longitude points based on the descriptor_180 points,
    then we need a function to convert into the coordinates recognized by shapely.

    Parameters
    ----------
    lonInput_180: numpy.ndarray
        Array of input longitude vertex values in the range [-180,180].
        Assume a descriptor_180 projection (centered at AM, but AM is labeled as 0deg on figure).


    Returns
    ----------
    lonInput_shapely: numpy.ndarray
        Array of longitudes that will be recognized in the x_AM_mask function, which uses shapely to identify if the mask will cross the anti-meridian.
        lonInput_180 (-180,0) becomes shapely(0,180)
        lonInput_180 (0,180) becomes shapely (-180,0)
    """
    lonInput_shapely = np.where(lonInput_180 > 0, lonInput_180 - 180, lonInput_180 + 180)

    return lonInput_shapely
    
# we first need to remap the Cartesian (lat,lon) coordinates into stereographic coordinates
def stereographic_projection(lon_rad, lat_rad, projection = 'South-Polar'):
    """
    Project lat (varphi) and lon (theta) coordinates onto a South-Polar or North-Polar stereographic plane.
    See github.com/hdrake/sectionate/sectionate/transports.py for original function

    Parameters:
    ----------
    lon_rad: xarray.core.dataset.Dataset or numpy.ndarray
        Longitude in radians in range (0, 2pi] where 0/2pi is the meridian.
        Note that this is essentially the angle component of a polar coordinate. 
        
    lat_rad: xarray.core.dataset.Dataset or numpy.ndarray
        Latitude in radians in range (-pi/2, pi/2) where 0 is the equator.
        Note that ths is essentially the angle component of a polar coordinate. 

    projection: str
        String denoting if the projection plane should be tangent to the South Pole ('South-Polar') or North Pole ('North-Polar').
        'South-Polar' centers the South Pole, and the North Pole is at r=infinity.
        'North-Polar' centers teh North Pole, and the South Pole is at r=infinity.

    Returns:
    ----------
    x: xarray.core.dataset.Dataset or numpy.ndarray
        Matches datatype of lon_rad input.
        Array of x-components of lon_rad in Cartesian coordinates. 'x' is the distance from the pole in the x-direction.
        x = cos(theta) * sin(varphi) / (1 - cos(varphi)) <-- South-Polar formuation

    y: xarray.core.dataset.Dataset or numpy.ndarray
        Matches datatype of lat_rad input.
        Array of y-components of lat_rad in Cartesian coordinates. 'y' is the distance from the pole in the y-direction.
        y = sin(theta) * sin(varphi) / (1 - cos(varphi)) <-- South-Polar formulation
    
    """

    theta = -lon_rad
    varphi = np.pi/2 - lat_rad

    if projection == 'South-Polar':

        # Set up so that (0,1), P(1,varphi), and S(P) = (r,-1) are all on the same line where P is a point on the unit circle in polar coordinates.
        # since P is denoted with polar coordinates, and we want a line, convert P(1,varphi) to P(x,y) where 
        # x = sin(varphi) and y = cos(varphi)
        # Note that this set up would result in r being doubled what is actually coded. This is fine if you are comparing points in the projection to each other.
        
        r = np.sin(varphi) / (1 - np.cos(varphi))
    if projection == 'North-Polar':

        # same as 'South-Polar' but set up so the the line tangent to the unit circle passes through (0,-1), P(1,varphi), S(P) = (r,1)
        r = np.sin(varphi) / (1 + np.cos(varphi))
        
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    return x,y

# creat a mask using the points in the stereographic projection as vertices
def mask_from_points(x, y, mesh_x, mesh_y):
    """
    Given a set of target points for polygon vertices, create a dataarray mask of all cells within that polygon.
    Does not require dealing with anti-meridian b/c input x, y, mesh_x, mesh_y are expected to be stereographically projected.

    Parameters
    ----------
    x: numpy.ndarray
        Array of input Cartesian x-coordinates in terms of distance from origin (North or South Pole)
        
    y: numpy.ndarray
        Array of input Cartesian y-coordinates in terms of distance from origin (North or South Pole)

    mesh_x: xarray.core.dataset.Dataset
        Mesh/grid longitudes (x) that have been converted into Cartesian coords.

    mesh_y: xarray.core.dataset.Dataset
        Mesh/grid latitudes (y) that have been covnerted into Cartesian coords. 
        
    Returns
    ----------
    mask: xarray.DataArray
        Mask of nCells that are inside the polygon defined by given vertices (lonInput,latInput)
    """
    polygon = shapely.Polygon(zip(x,y))
    points = shapely.points(mesh_x.values, mesh_y.values)
    mask_polygon = shapely.contains_xy(polygon, mesh_x.values, mesh_y.values)
    mask = xr.DataArray(mask_polygon,
                        coords={'nCells' : mesh_x.nCells},
                        dims=['nCells']).astype(int)

    return mask

# ***************************************************************************************
    
# --------- FUNCTIONS TO CALCULATE BUDGET TERMS --------------

def format_transect_data(ds,edges):
    """
    Reformat data to keep track of edge order for plotting purposes. Fix land cell mask code to only apply mask to variables with coordinates (nCells). 
    ## Note: this is hard-coded to then add back normalVelocity(nEdges) because the land mask is applied to all of the datavariables, regardless of coordinates. 
    ## Note: this means, for larger datasets, you will have to find a way to add back all other datavariables that have nEdge coordinates

    Parameters:
    ----------
    ds: xarray.core.dataset.Dataset
        global simulation dataset with coordinates from mesh/grid information dataset
        This can be formatted using mps.add_grid_info_coords
        
    edges: numpy.ndarray
        array of edges inside a mask (defined using either mps.open_transect_from_alg or mps.open_from_mask)

    Returns:
    -------
    ds_transect_edges.nCells : xarray.core.dataarray.DataArray
        dataarray created from'cellsOnEdge' datavariable with coordinates (nEdges,TWO) such that the only nEdges included are in the transect (not the entire global dataset)
        land cells are represented by nans

    ds_transect_edges: xarray.core.dataset.Dataset
        simulation dataset with coordinates nEdges such that the only nEdges included are in the transect (not the entire global dataset)
    """
    xr_cellsOnTransectEdges = n_to_xr_idx(ds.cellsOnEdge.isel(nEdges = edges))
    
    # create mask where land cells (nans) are zeros
    nans_cellMask = ds.cellsOnEdge.isel(nEdges = edges) == 0
    
    # conduct an isel
    ds_transect_edges_raw = ds.isel(nEdges = edges, nCells = xr_cellsOnTransectEdges)
    ds_transect_edges_raw['dvEdge'] = ds_transect_edges_raw.dvEdge.expand_dims(TWO=2)
    
    # apply the nans_cellMask (where (identified by edges) the cellsOnEdge should be 0 but is actually currently -1)
    ds_transect_edges = ds_transect_edges_raw.where(~nans_cellMask)
    ds_transect_edges['nCells'] = ds.nCells.where(~nans_cellMask)
    
    # applying the nCells mask messes up the format of the normalVelocity datavariable that depends on nEdges
    # to fix this, preserve the normalVelocity dataset. Then add it back to the new dataset
    nEdge_normalVelocity_ds = ds_transect_edges_raw.normalVelocity
    ds_transect_edges['normalVelocity'] = nEdge_normalVelocity_ds
    
    # make a datavariable that holds the order of the nEdges in the transect
    ds_transect_edges['transect_edgesOrdered'] = xr.DataArray(np.arange(0,edges.size),dims='nEdges')
    
    # we now have a dataset with cells and edges that are bordering the transect surrounding the mask
    ds_transect_edges = ds_transect_edges.assign_coords({'transect_edgesOrdered': ds_transect_edges.transect_edgesOrdered})
    
    return ds_transect_edges.nCells, ds_transect_edges

def calculate_velo_into_mask(ds_transect_edges, global_ds, mask, edges, datavariable='normalVelocity'):
    """
    Calculate the normal velocity into the mask
    Positive --> into the mask
    Negative --> out of the mask
    
    Parameters
    ----------
    ds_transect_edges: xarray.core.dataset.Dataset
        dataset containing normal velocities to nEdges with coordinates nEdges such that the only nEdges included are in the transect (not the entire global dataset)

    datavariable: str
        string denoting a datavariable in the ds_transect_edges dataset. datavariable must sit on nEdges. We will calculate the flux of this datavariable in calculate_transport_into_mask.
    
    xr_cellsOnTransectEdges: xarray.core.dataarray.DataArray
        dataarray of 'cellsOnEdge' datavariable with coordinates (nEdges,TWO) such that the only nEdges included are in the transect (not the entire global dataset)

    global_ds: xarray.core.dataset.Dataset
        dataset containing grid characteristics for the entire global dataset (not just the masked area or the transect)

    mask: xarray.core.dataset.Dataset
        dataset containing mesh face (vertex/edge/facet) variables of the mask. 

    edges: numpy.ndarray
        array of edges inside a mask (defined using either mps.open_transect_from_alg or mps.open_from_mask)

    Returns
    -------
    ds_transect_edges_NaNs: xarray.core.dataset.Dataset
        original ds_transect_edge dataset with ['veloIntoMask'] datavariable with NaNs filling the land grid cells.
        
    """

    ds_transect_edges['veloIntoMask'] = xr.zeros_like(ds_transect_edges[datavariable])
    
    # find transect edges that border land using the cellsOnEdge variable from the mesh
    xr_transect_edgesOnLand_TWO0 = ds_transect_edges.nEdges.where(np.isin(ds_transect_edges.cellsOnEdge.isel(TWO=0),0))
    xr_transect_edgesOnLand_TWO1 = ds_transect_edges.nEdges.where(np.isin(ds_transect_edges.cellsOnEdge.isel(TWO=1),0))
    xr_transect_edgesOnLand = np.union1d(xr_transect_edgesOnLand_TWO0, xr_transect_edgesOnLand_TWO1)
    
    # find transect edges that border ocean (all transect edges NOT bordering land)
    xr_transect_edgesOnOcean = np.setxor1d(edges, xr_transect_edgesOnLand)
    
    # find the cells that lie on the transect open ocean edges
    n_transect_cellsOnOceanEdges = ds_transect_edges.cellsOnEdge
    xr_transect_cellsOnOceanEdges = n_to_xr_idx(n_transect_cellsOnOceanEdges)
    
    # select all the cells inside the mask
    xr_cells_inside, ignore_xr_edges_inside, ignore_xr_vertices_inside = xr_inside_mask_info(global_ds,mask)
    
    # determine if the normal velocity points into or out of the mask 
    for i in range(0,len(xr_transect_cellsOnOceanEdges)):
        for j in range(0,len(ds_transect_edges.Time)):
            cellsOnSelectedEdge = xr_transect_cellsOnOceanEdges.isel(nEdges = i)
            selectedEdge = np.int32(ds_transect_edges.nEdges.isel(nEdges = i))
            selectedMonth = ds_transect_edges.Time.isel(Time=j)
    
            if cellsOnSelectedEdge.isel(TWO=0).isin(xr_cells_inside): # if A is inside the mask
                ds_transect_edges.veloIntoMask.loc[dict(Time = selectedMonth, nEdges = selectedEdge)] = ds_transect_edges[datavariable].loc[dict(Time = selectedMonth, nEdges = selectedEdge)] * -1
    
            elif cellsOnSelectedEdge.isel(TWO=1).isin(xr_cells_inside): # if B is inside the mask
                ds_transect_edges.veloIntoMask.loc[dict(Time = selectedMonth, nEdges = selectedEdge)] = ds_transect_edges[datavariable].loc[dict(Time = selectedMonth, nEdges = selectedEdge)] * 1

    return ds_transect_edges

def calculate_transport_into_mask(ds_transect_edges):
    """
    Calculate the normal transport into the mask from normal velocity
    Positive --> into the mask
    Negative --> out of the mask

    Parameters:
    ----------
    ds_transect_edges: xarray.core.dataset.Dataset
        dataset containing veloIntoMask variable with coordinates nEdges such that the only nEdges included are in the transect (not the entire global dataset)

    Returns:
    -------
    ds_transect_edges: xarray.core.dataset.Dataset
        original ds_transect_edge dataset with ['transportIntoMask_Sv'] variable
    """
    # calculate the area of the edge-layerThickness plane that the normal velocity moves through
    # interpolate layer thickness onto nEdges
    ds_transect_edges['layerThickness_Edge'] = ds_transect_edges.layerThickness.mean(dim='TWO')
    
    # get the edge length for all edges in transect
    ds_transect_edges_dv = ds_transect_edges.dvEdge
    
    # calculate the cross-sectional area of the transect by multiplying the layer-thickness of the edge by the length of the edge
    transect_area = ds_transect_edges.layerThickness_Edge * ds_transect_edges_dv

    transport = transect_area * ds_transect_edges.veloIntoMask / 10**6
    ds_transect_edges['transportIntoMask_Sv'] = transport

    # take the mean of the nCell values (since for each edge, the nCell values should be the same anyways)
    # this will put the transportIntoMask_Sv datavaraible in coordinates of nEdges instead of nCells
    ds_transect_edges['transportIntoMask_Sv'] = transport.mean(dim='TWO')

    return ds_transect_edges


def transport_in_density_coords(ds_transect_edges, target_coords):
    """
    Remap the transport values that are currently in depth-space to density space

    Parameters:
    ----------
    ds_transect_edges: xarray.core.dataset.Dataset
        dataset containing timeMonthly_avg_potentialDensity variable with coordinates nEdges and vertical coordinates of nVertLevels

    target_coords: numpy.ndarray
        array of desired coordinate values for potential density

    Returns:
    -------
    ds_transect_edges: xarray.core.dataset.Dataset
        original ds_transect_edge dataset with ['timeMonthly_avg_potentialDensity_EdgeP1'] data variable with spatial coordinates of (nEdges, nVertLevelsP1)

    transport_transformed_cons: xarray.core.dataarray.DataArray
        dataset of transport transformed from (nEdges,nVertLevels) to (nEdges, timeMonthly_avg_potentialDensity_EdgeP1)
    """

    # now that we have transport calculated using an average of the TWO cells sitting on nEdges,
    # we can do an ffill to replace all these nans with potentialDensity values of the last ocean cell above them
    # this allows us to do an intperolation followed by an xgcm transform to get transport by density class
    ds_transect_edges['potentialDensity_Edge'] = ds_transect_edges.potentialDensity.ffill(dim='nVertLevels',
                                                                                                                         limit=1
                                                                                                                         ).mean(dim='TWO')

    # interpolate the potential density values onto nVertLevelsP1 coordinates
    # create an xgcm grid
    grid = Grid(ds_transect_edges, coords={'Z':{'center':'nVertLevels','outer':'nVertLevelsP1'}},periodic=False,autoparse_metadata=False)

    # interpolate
    ds_transect_edges['potentialDensity_EdgeP1'] = grid.interp(ds_transect_edges.potentialDensity_Edge,
                                                                               'Z',
                                                                               boundary='extend'
                                                                              )

    # transform
    transport_transformed_cons = grid.transform(ds_transect_edges.transportIntoMask_Sv,
                                                'Z',
                                                target_coords,
                                                method='conservative',
                                                target_data = ds_transect_edges.potentialDensity_EdgeP1)
    
    return ds_transect_edges, transport_transformed_cons


def transport_in_density_space_from_ds(ds, edges, mask, target_coords):
    """
    Calculate the transport in density space from a dataset. Combines all above transport calculation functions

    Parameters:
    ----------

    Returns:
    -------
    """
    xr_cellsOnTransectEdges , dss_transect_edges = format_transect_data(ds, edges)
    dss_transect_edges_vIM = calculate_velo_into_mask(dss_transect_edges, ds, mask, edges) 
    dss_transect_edges_vIM = calculate_transport_into_mask(dss_transect_edges_vIM)
    dss_transect_edges_vIM, transport_transformed_cons = transport_in_density_coords(dss_transect_edges_vIM, target_coords)

    return dss_transect_edges_vIM, transport_transformed_cons


def transports_in_density_space_all_functions(ds,lats,lons,path,filename,geojson_file_name,tags,author, target_coords,method):
    """
    Calculate the transport in density space from scratch (create transect, mask, calculate transport)
    Parameters:
    ----------

    Returns:
    -------
    """
    if method == 'alg':
        edges, vertices, mask = open_transect_from_alg(ds,lats,lons,path,filename,geojson_file_name,tags,author)
    if method == 'mask':
        edges, vertices, mask =  open_from_mask(ds,path,filename,geojson_file_name, tags, author)
        
    dss_transect_edges_vIM, transport_transformed_cons = transport_in_density_space_from_ds(ds,edges, mask, target_coords)

    return edges, vertices, mask, dss_transect_edges_vIM, transport_transformed_cons
