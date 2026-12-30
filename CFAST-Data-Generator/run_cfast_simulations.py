# Writes a CFAST input file for each scenario in the parameter table and runs CFAST on it.
# Usage: python run_cfast_simulations.py --input_csv Input_parameter.csv --output_dir cases
# Author: Pegah Aghabozorgi

# =============================
# 1. Constants and Imports
# =============================
import os
import sys
import math
import time
import shutil
import logging
import subprocess
from pathlib import Path
from math import sqrt
import psutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from openpyxl import load_workbook
import py7zr
import argparse

# get output directory from command line arguments
parser = argparse.ArgumentParser(description="Run CFAST simulations with specified output directory.")
parser.add_argument('--input_csv', '-i', type=str, required=True, help='Input CSV file with simulation parameters')
parser.add_argument('--output_dir', '-o', type=str, required=True, help='Output directory for simulation results')
args = parser.parse_args()
input_csv = args.input_csv
output_dir = args.output_dir


# Constants
CFAST_EXECUTABLE = Path("C:/Program Files/firemodels/cfast7/cfast")  # Path to the CFAST executable
CFAST_VERSION = '7700'  # CFAST version
Fire_RR = 120  # Default fire resistance in minutes
alpha_time = 150.0  # time needed to reach a rate of heat release of 1 MW
ISO_834_BASE_TEMP = 20.0  # Base temperature for ISO 834 in Celsius
ISO_834_CONST = 345  # Constant for ISO 834 curve
n_opening = 2 # Number of openings to the outside
number_portal_frames = 1# Number of compartment
n_opening_int = 0  # number of internal openings between compartments
A_carbon = 6
A_chlorine = 0
A_hydrogen = 10
A_nitrogen = 0
A_oxigen = 5 
HC = 17500.0 # HEAT_OF_COMBUSTION
f_source_height = 0
f_area = 36.0 #m2
fire_width = sqrt(f_area)
CO_Y = 0.005
ST_Y = 0.015
HCN_Y = 0
HCL_Y = 0
max_HRR_allowable = 100000  # kW (defined on the platform)
# =============================
# 2. Utility Functions
# =============================
def SaveChartResults(target_dir, output_file_name_no_ext, time_simulation, Fire_RR):
	comp_data = pd.read_csv(target_dir / f"{output_file_name_no_ext}_compartments.csv")
	dev_data = pd.read_csv(target_dir / f"{output_file_name_no_ext}_devices.csv")
	time_x = comp_data['Time']

	ULT = comp_data[f'ULT_1']
	LLT = comp_data[f'LLT_1'] 
	HGT = comp_data[f'HGT_1']

	ST = dev_data['SENSGAST_66']

	# Filter and prepare data
	xa = time_x[3:].astype(float).tolist()
	ya = ULT[3:].astype(float).tolist() 
	yb = LLT[3:].astype(float).tolist()
	yc = HGT[3:].astype(float).tolist()
	yd = ST[3:].astype(float).tolist()

	xa_min = [t/60 for t in xa]  # Convert to minutes
	y_ISO_834 = [iso_834_curve(t) for t in xa]

	# Create figure and axis objects with specific size
	fig, ax = plt.subplots(figsize=(10, 6))
	
	# Plot temperature curves
	plt.ioff()
	plt.style.use('classic')
	ax.plot(xa_min, y_ISO_834, c='k', label='ISO834')
	ax.plot(xa_min, yd, c='r', label='ST')
	ax.plot(xa_min, ya, c='g', label='ULT') 
	ax.plot(xa_min, yb, '--b', label='LLT')
	ax.legend(loc="upper right")

	x_max = int(math.ceil(xa_min[-1]/10)*10)
	ax.set_xlim([0, x_max])
	ax.set_xticks(range(0, x_max+1, max(1, x_max//10)))

	y_max = max(max(ya), max(yb), max(yd))
	y_max = int(math.ceil(y_max/100)*100 + 100)
	y_max = max(1000, y_max)
	ax.set_ylim([0, y_max])
	ax.set_yticks(range(0, y_max+1, 100))

	ax.set_xlabel('time (min)')
	ax.set_ylabel('Temperature (C)')
	ax.grid()
	
	# Save figure
	fig.savefig(target_dir / f"MAIN_RESULTS_{output_file_name_no_ext}.png", dpi=150)
	plt.close(fig)

	# Write summary results
	results_file_name = f"MAIN_RESULTS_{output_file_name_no_ext}.txt"
	with open(target_dir / results_file_name, 'w') as results_file:
		results_file.write("LOCALIZED FIRE\n")
		results_file.write(f"Simulation_name: {output_file_name_no_ext}\n")
		results_file.write(f"Fire Resistance rating (min): {Fire_RR}\n")
		results_file.write(f"Simulation_fire_time (sec): {time_simulation}\n")
		results_file.write("Time (min)\tTemp._(C)\n")

		for t, temp in zip(xa_min, yd):
			results_file.write(f"{round(t,2)}\t\t{round(temp,2)}\n")

		results_file.write("\n")
		results_file.write("Simulation_name\t\tmax_ST_(C)\tmax_ULT_(C)\tmax_LLT_(C)\n")
		results_file.write("\n")
		results_file.write(f"{output_file_name_no_ext}\t\t{round(max(yd),0)}\t\t{round(max(ya),0)}\t\t{round(max(yb),0)}\n")

def run_single_simulation(input_file):
	"""Run a single CFAST simulation and return the process object"""
	try:
		# Convert input_file to absolute path using Path
		input_path = Path(input_file).resolve()
		parent_dir = input_path.parent.resolve()

		process = subprocess.Popen(
			['C:/Program Files/firemodels/cfast7/cfast', input_path, '-f', '-n'],
			cwd=parent_dir,
			stdout=subprocess.PIPE,
			stderr=subprocess.PIPE
		)
		time.sleep(5)  # Give it a moment to start
		return process
	except Exception as e:
		print(f"Failed to start CFAST simulation: {e}")
		return None
	
def check_simulation_completed(iteration, target_dir):
	"""Check if a simulation is already completed by reading log file and the last line"""
	if not target_dir.exists():
		return False
		
	log_path = os.path.join(target_dir, f"CFAST_Warehouse_ID_{iteration+1}.log")
	if not os.path.exists(log_path):
		return False
	with open(log_path, 'r') as log_file:
		lines = log_file.readlines()
		if not lines:
			return False
		last_line = lines[-1].strip()
		if "Normal exit from CFAST" in last_line:
			return True
		else:
			return False
	return False

def Save7zFile(target_dir, output_file_name_no_ext, idx):
    sf_files = list(target_dir.glob("*.sf"))
    if sf_files:
     try:
      if (target_dir / f"{output_file_name_no_ext}.7z").exists():
								# delete the existing 7z file
       (target_dir / f"{output_file_name_no_ext}.7z").unlink()
								
							# Create the .7z archive and add the files
      with py7zr.SevenZipFile(target_dir / f"{output_file_name_no_ext}.7z", 'w') as archive:
       for file in sf_files:
        archive.write(file, arcname=file.name)  # arcname keeps just the filename
      print(f"Created 7z file for iteration {idx+1}.")
	  # delete all *.sf files
      for sf_file in sf_files:
       sf_file.unlink()
     except subprocess.CalledProcessError as e:
      print(f"Failed to create 7z file: {e}")

#material properties
def write_matl(file, id, name, cond, density, cp, thickness, emissivity):
	file.write(
		f"&MATL ID = '{id}' MATERIAL = '{name}', CONDUCTIVITY = {cond:.3f} DENSITY = {density:.0f} SPECIFIC_HEAT = {cp:.2f}, THICKNESS = {thickness:.2f} EMISSIVITY = {emissivity:.2f} /\n")


#compartment properties
def write_compartment(file, comp_id, corners, thickness, grid =(50,50,50), leak=(0.00017,6.6e-06)):
	(x0, y0, z0), (x1, y1, z1) = corners
	depth, height, width= y1-y0, z1-z0, x1 - x0
	ct, wt, ft = thickness
	file.write(
		f"&COMP ID = 'Comp {comp_id}' DEPTH = {depth:.2f} HEIGHT = {height:.3f} WIDTH = {width:.2f} "
		f"CEILING_MATL_ID = 'MAT_CEILING' CEILING_THICKNESS = {ct:.2f} "
		f"WALL_MATL_ID = 'MAT_WALL' WALL_THICKNESS = {wt:.2f} "
		f"FLOOR_MATL_ID = 'MAT_FLOOR' FLOOR_THICKNESS = {ft:.2f} "
		"ORIGIN = 0, 0, 0 "
		f"GRID = {grid[0]}, {grid[1]}, {grid[2]} LEAK_AREA_RATIO = {leak[0]:.5f}, {leak[1]:.7f} /\n")


# Opening properties	
def write_wall_vent(file, idx, comp_id, opening, width, face, offset):
	(x0,y0,z0), (x1,y1,z1) = opening
	height = z1 - z0
	file.write(
		f"&VENT TYPE = 'WALL' ID = 'WallVent_{idx}' COMP_IDS = 'Comp {comp_id}', 'OUTSIDE', "
		f"BOTTOM = {z0:.2f} HEIGHT = {height:.2f}, WIDTH = {width:.2f} "
		f"FACE = '{face}' OFFSET = {offset:.2f} /\n")


def write_ceiling_vent(file, idx, comp_id, area, coord):
	x_mid, y_mid, z = coord
	file.write(
		f"&VENT TYPE = 'CEILING' ID = 'CeilFloorVent_{idx}' "
		f"COMP_IDS = 'OUTSIDE', 'Comp {comp_id}' AREA = {area:.2f} "
		f"SHAPE = 'SQUARE' OFFSETS = {x_mid:.2f}, {y_mid:.2f} /\n")


def write_fire_tables(file, time_t1, time_t2, max_HRR, alpha_time, f_source_height, f_area, yields, time_simulation, max_f_time):
	CO_Y, ST_Y, HCN_Y, HCL_Y = yields
	file.write("&TABL ID = 'New Fire 3' LABELS = 'TIME','HRR','HEIGHT','AREA','CO_YIELD','SOOT_YIELD','HCN_YIELD','HCL_YIELD','TRACE_YIELD'  /\n")
	t = 0
	while t < time_t1:
		heat = 1000* math.pow(t/alpha_time,2)
		file.write(
			f"&TABL ID = 'New Fire 3', DATA = {t:.0f}, {heat:.0f}, {f_source_height:.2f}, {f_area:.2f}, "
			f"{CO_Y:.3f}, {ST_Y:.3f}, {HCN_Y:.3f}, {HCL_Y:.3f}, 0 /\n")
		t += 15

	# peak and plateau
	file.write(
		f"&TABL ID = 'New Fire 3', DATA = {time_t1:.0f}, {max_HRR:.0f}, {f_source_height:.2f}, {f_area:.2f}, "
		f"{CO_Y:.3f}, {ST_Y:.3f}, {HCN_Y:.3f}, {HCL_Y:.3f}, 0 /\n")
	if time_t1 != time_t2:
		file.write(
			f"&TABL ID = 'New Fire 3', DATA = {time_t2:.0f}, {max_HRR:.0f}, {f_source_height:.2f}, {f_area:.2f}, "
			f"{CO_Y:.3f}, {ST_Y:.3f}, {HCN_Y:.3f}, {HCL_Y:.3f}, 0 /\n"
		)

	# decay or end
	if time_simulation < max_f_time:
		heat = -max_HRR*(time_simulation-time_t2)/(max_f_time-time_t2) + max_HRR
		t_end = time_simulation
	else:
		heat = 0.0
		t_end = max_f_time
	
	last_heat = heat
	# interpolate N points between t2 and t_end
	# Choose N proportional to the time interval, e.g., 1 point per 300 seconds, minimum 2, maximum 50
	if t_end > time_t2:
		interval = t_end - time_t2
		N = min(max(int(interval // 400), 2), 50)
		t_points = np.linspace(time_t2, t_end, N+1)[1:-1]  # exclude t2 and t_end, keep only interior points
		for t in t_points:
			heat = -max_HRR * (t - time_t2) / (t_end - time_t2) + max_HRR
			file.write(
				f"&TABL ID = 'New Fire 3', DATA = {t:.0f}, {heat:.0f}, {f_source_height:.2f}, {f_area:.2f}, "
				f"{CO_Y:.3f}, {ST_Y:.3f}, {HCN_Y:.3f}, {HCL_Y:.3f}, 0 /\n"
			)
		
	file.write(
			f"&TABL ID = 'New Fire 3', DATA = {t_end:.0f}, {last_heat:.0f}, {f_source_height:.2f}, {f_area:.2f}, "
			f"{CO_Y:.3f}, {ST_Y:.3f}, {HCN_Y:.3f}, {HCL_Y:.3f}, 0 /\n"
		)

def iso_834_curve(time_seconds):
	if time_seconds <= 0:
		return ISO_834_BASE_TEMP
	return ISO_834_BASE_TEMP + ISO_834_CONST * math.log10(8* time_seconds / 60.0 + 1.0)

def compute_area(p0,p1):
	dx, dy, dz = abs(p1[0] - p0[0]), abs(p1[1] - p0[1]), abs(p1[2] - p0[2])
	return (dx + dy) * dz

def compute_opening_coord(xo, yo, Length_i, span_i, width_door, height_door):
    # front wall
    if yo == -Length_i / 2:
        y1 = y2 = 0
        x1 = (span_i/2) + xo - (width_door / 2)
        x2 = (span_i/2) + xo + (width_door / 2)

    # back wall
    elif yo == Length_i / 2:
        y1 = y2 = Length_i
        x1 = (span_i/2) + xo - (width_door / 2)
        x2 = (span_i/2) + xo + (width_door / 2)

    # left wall
    elif xo == -span_i / 2:
        x1 = x2 = 0
        y1 = (Length_i/2) + yo - (width_door / 2)
        y2 = (Length_i/2) + yo + (width_door / 2)

    # right wall
    elif xo == span_i / 2:
        x1 = x2 = span_i
        y1 = (Length_i/2) + yo - (width_door / 2)
        y2 = (Length_i/2) + yo + (width_door / 2)

    else:
        raise ValueError("Opening is not on any wall")

    return [x1, y1, 0.0, x2, y2, height_door]

# =============================
# 3. Input Data Handling
# =============================
# Get input from csv. file
base_path = Path.cwd() # Where the folder with CFAST results will be saved

# read the csv file and skip the first row
inp_csv = pd.read_csv(input_csv, skiprows=1, header=None) # read the csv file

inp_data = inp_csv.values.tolist() # convert to list
inp_data_len = len(inp_data) # get the length of the list
start_index = 0
end_index = inp_data_len
completed = 0
total_simulations = end_index - start_index

for iteration in range(start_index,end_index):
	span_i = float(inp_data[iteration][1]) # Span of the compartment (m)
	Length_i = float(inp_data[iteration][2]) # Length of the compartment (m)
	Height_i = float(inp_data[iteration][3]) # Height of the compartment (m)
	f_location_xo = float(inp_data[iteration][4]) # Fire location center at x direction
	f_location_yo = float(inp_data[iteration][5]) # Fire location center at y direction
	FLD = float(inp_data[iteration][6]) # Fire Load density (MJ/m2) [1755, 3510, 7020]
	Opening_factor = float(inp_data[iteration][7]) # Opening factor (m2/m2) [0.01, 0.02, 0.04]
	Skylight_factor = float(inp_data[iteration][8]) # Skylight factor (m2/m2) [0, 0.02, 0.04]
	Opening_location_xo1 = float(inp_data[iteration][9]) # Opening location 1: x direction
	Opening_location_yo1 = float(inp_data[iteration][10]) # Opening location 1: y direction
	Opening_location_zo1 = float(inp_data[iteration][11]) # Opening location 1: z direction
	Opening_location_xo2 = float(inp_data[iteration][12]) # Opening location 2: x direction
	Opening_location_yo2 = float(inp_data[iteration][13]) # Opening location 2: y direction
	Opening_location_zo2 = float(inp_data[iteration][14]) # Opening location 2: z direction
	Radiative_fraction = float(inp_data[iteration][15]) # Radiative fraction

	area_total = 2*(span_i*Length_i + span_i*Height_i + Length_i*Height_i) # Total surface area of the compartment (m2)
	if not Opening_location_zo1 == Opening_location_zo2:
		print(f"Error: Opening heights are not the same for index {iteration}.")
		continue
	height_door = 2* Opening_location_zo1 # Opening height (m)
	opening_area = Opening_factor * area_total / sqrt(height_door) # Opening area (m2)
	width_door = 0.5* opening_area /height_door # Opening width (m)	

	
	#INPUT DATA for interface
	compartment_coord = [[0,0, 0, span_i , Length_i, Height_i]] # -> dimension and location of compartment
	ID_compartment = [1, 1]  # Compartment ID with opening to the outside

	opening_1_coord = compute_opening_coord(Opening_location_xo1, Opening_location_yo1, Length_i, span_i, width_door, height_door)

	opening_2_coord = compute_opening_coord(Opening_location_xo2, Opening_location_yo2, Length_i, span_i, width_door, height_door)

	opening_coord = [opening_1_coord, opening_2_coord]
	
	ID_comp_vent_int = [[]]  # Compartment identification with purlins in between
	opening_int_coord = [[]]  # Dimensions and locations of openings in between

	
	# Thermal properties of compartmentation elements
	#CEILING
	ceiling_thickness = 0.04 # ROCKWOOL
	ceiling_specific_heat = 1.03
	ceiling_conductivity = 0.037
	ceiling_mass_density = 60
	ceiling_emissivity = 0.9
	#WALL
	wall_thickness = 0.04 # ROCKWOOL
	wall_specific_heat = 1.03
	wall_conductivity = 0.037
	wall_mass_density = 60
	wall_emissivity = 0.9
	#FLOOR
	floor_thickness = 0.2 # CONCRETE
	floor_specific_heat = 1.0
	floor_conductivity = 1.6
	floor_mass_density = 2300
	floor_emissivity = 0.9


	#Files

	output_file_name_no_ext = f"CFAST_Warehouse_ID_{iteration+1}" # CFAST file name

	folder_name = f"{output_dir}/{iteration+1}" # Folder name where the results will be saved

	#OTHER INPUT DATA

	output_file_name = f"{output_file_name_no_ext}.in"  # with extension
	results_output_file_name = f"MAIN_RESULTS_{output_file_name_no_ext}.txt"
	target_dir = base_path / folder_name  # Directory where the results will be saved
	input_file = target_dir / output_file_name  # Full path to the input file
	results_file = target_dir / results_output_file_name  # Full path to the results file

	# Check if simulation is already completed
	if os.path.exists(input_file):
		print(f"File {input_file} already exists. Skipping iteration {iteration+1}.")
		# check if 7z file exists
		if not (target_dir / f"{output_file_name_no_ext}.7z").exists():
			Save7zFile(target_dir, output_file_name_no_ext, iteration)
		continue

	target_dir.mkdir(parents=True, exist_ok=True)  # Create the directory if it does not exist
	
	#Ensure files exist (touch)
	input_file.touch(exist_ok = True)
	results_file.touch(exist_ok = True)


	myDict_compartments = {}
	for index,coords in enumerate(compartment_coord, start=1):
		if len(coords) != 6:
			raise ValueError(f"Compartment ID {iteration} expected 6 values, got {len(coords)}")
		p0, p1 = coords[:3], coords[3:]
		myDict_compartments[f'Comp_{index}'] = [p0, p1]  # Store the coordinates as a list of lists


	# Openings between compartments
	facade_int = []
	h_width_int = []
	openings_offset_int_aux = []
	openings_offset_int = []

	for sublist in ID_comp_vent_int:
		sublist.sort()

	
	myDict_openings_int = {}
	for index, coords in  enumerate(opening_int_coord, start=1):
		if len(coords) != 6:  # Ensure the coordinates list has exactly 6 elements
			continue
		p0,p1= coords[:3], coords[3:]
		myDict_openings_int[f"open_int_{index}"] = [p0, p1]


	# Openings to the outside
	h_width = [] # width of the openings
	facade = []  # FRONT, REAR, LEFT, RIGHT
	openings_offset_aux = []
	openings_offset = []


	myDict_openings = {}
	myDict_openings_area = {} 
	vertical_openings_area = []


	for index, coords in enumerate(opening_coord, start=1):
		if len(coords) != 6:
			continue
		p0, p1 = coords[:3], coords[3:]
		myDict_openings[f'open_{index}'] = [p0 , p1]


	# Calculate the vertical opening area for each compartment
	myDict_openings_area = {f'open_area_comp_{index}': [] for index in range(1, number_portal_frames + 1)}

	for index, coords in enumerate(opening_coord, start=1):
		
		p0, p1 = myDict_openings[f'open_{index}']
		area = compute_area(p0, p1)

		myDict_openings_area[f'open_area_comp_{ID_compartment[index-1]}'].append(area)


	max_area = 0
	fire_compartment_loc = None
	for index in range(1,number_portal_frames+1):
		total = sum(myDict_openings_area[f'open_area_comp_{index}'])
		if total > max_area:
			max_area = total
			fire_compartment_loc = index

	
	#Opening on the roof
	if Skylight_factor == 0:
		n_vent_hor = 0

	elif Skylight_factor > 0 and Skylight_factor <= 0.05:
		n_vent_hor = 4

	elif Skylight_factor > 0.05 and Skylight_factor <= 0.10:
		n_vent_hor = 8
	else:
		print("Error: Percentage of horizontal openings is not valid. It should be between 0% and 10% !")


	# Global coordinates -> #Fire Location
	p0, p1 = myDict_compartments[f'Comp_{fire_compartment_loc}']

	for index, (p0,p1) in enumerate(myDict_compartments.values(), start=1):
		x0, y0, _ = p0
		x1, y1, _ = p1
		if x0 - (span_i/2) <= f_location_xo <= x1 + (span_i/2) and y0 - (Length_i/2) <= f_location_yo <= y1 + (Length_i/2):
			f_location_x = f_location_xo - (x0 - (span_i/2))
			f_location_y = f_location_yo - (y0 - (Length_i/2))
			num_f_compartimento = index
			f_compartimento = str(index)
			break


	av_ext = sum(compute_area(p0,p1) for p0, p1 in myDict_openings.values())
	h_list_ext = sum((abs(p1[0] - p0[0]) + abs(p1[1] - p0[1])) * abs(p1[2] - p0[2])**2 for p0, p1 in myDict_openings.values())


	h_list_int = 0
	av_int = 0
	# only do this if there are internal openings
	if n_opening_int > 0:
		for comp_pair, coords in zip(ID_comp_vent_int, opening_int_coord):
			if num_f_compartimento in comp_pair:
				x0, y0, z0, x1, y1, z1 = coords

				dx= abs(x1 - x0)  # x2 - x1
				dy= abs(y1 - y0)  # y2 - y1
				dz= abs(z1 - z0)  # z2 - z1

				area_int = abs(dx + dy) * abs(dz)
				height_weight = area_int * abs(dz)

				av_int += area_int
				h_list_int += height_weight


	h_eq_ext = h_list_ext/av_ext

	if av_int > 0:
		h_eq_int = h_list_int/av_int
	else:
		h_eq_int = h_eq_ext
		av_int = av_ext


	# Calculate the floor area of the compartment and the fire compartment
	areas = [abs(p1[0] - p0[0]) * abs(p1[1] - p0[1]) for p0, p1 in myDict_compartments.values()]
	floor_area = sum(areas)  # Total floor area of all compartments
	floor_area_fire_comp = areas[num_f_compartimento - 1]  # Floor area of the fire compartment

	FL = FLD * f_area # MJ

	if Skylight_factor == 0:
		if av_ext < av_int:
			area = av_ext
			h_eq = h_eq_ext
		else:
			area = av_int
			h_eq = h_eq_int
		
		max_HRR = 0.10*0.8*17.5*area*math.sqrt(h_eq) #MW
		max_HRR = max_HRR*1000 #KW
		opening_area = area

	else:
		max_HRR = max_HRR_allowable

	max_HRR = min (max_HRR_allowable , max_HRR)


	# 1) Estimate fire growth and decay times
	time_t1 = alpha_time* math.sqrt(max_HRR/1000)
	
	# 2) Time when 70% fuel is burnt (t2): 
	time_t2 = ((0.7 *FL* 1000) - (1000 * time_t1 **3) / (3*alpha_time**2)) /max_HRR + time_t1
	
	# 3) If you burn out *before* reaching plateau, recalc from fuel only
	if time_t2 < time_t1:
		time_t1 = math.pow(3* 0.7 * FL * 1000 * alpha_time**2 /(10**3), 1/3)
		time_t2 = time_t1
		# the max HRR you actually get is α·t1², converted from kW to W
		max_HRR = 1000* math.pow((time_t1 / alpha_time),2)
	
	# 4) The time to maximum fire effect is the fuel‐limited or plateau time
	max_f_time = (0.30 * FL * 1000) * 2 / max_HRR + time_t2
	time_simulation = int(max_f_time + 4500)

	if time_simulation < Fire_RR*60:
		time_simulation = Fire_RR*60

	if check_simulation_completed(iteration, target_dir):
		completed += 1
		
		if completed % 50 == 0 or completed == total_simulations:
			print(f"Completed {completed} out of {total_simulations} simulations.")
		
		continue

	print(f"------>> {iteration+1} <<------")


	##################
	##################
	#CFAST CODE
	##################
	##################
	facade = []
	h_width = []
	openings_offset_aux = []
	for comp_id in ID_compartment:
		for items in myDict_openings:
			if myDict_openings[items][0][1] == myDict_openings[items][1][1] and myDict_openings[items][0][1] == myDict_compartments[f'Comp_{comp_id}'][0][1]:
				facade.append('FRONT')
				h_width.append(myDict_openings[items][1][0]-myDict_openings[items][0][0])
				openings_offset_aux.append(myDict_openings[items][0][0]-myDict_compartments[f'Comp_{comp_id}'][0][0])
			if myDict_openings[items][0][1] == myDict_openings[items][1][1] and myDict_openings[items][0][1] == myDict_compartments[f'Comp_{comp_id}'][1][1]:
				facade.append('REAR')
				h_width.append(myDict_openings[items][1][0]-myDict_openings[items][0][0])
				openings_offset_aux.append(myDict_openings[items][0][0]-myDict_compartments[f'Comp_{comp_id}'][0][0])
			if myDict_openings[items][0][0] == myDict_openings[items][1][0] and myDict_openings[items][0][0] == myDict_compartments[f'Comp_{comp_id}'][0][0]:
				facade.append('LEFT')
				h_width.append(myDict_openings[items][1][1]-myDict_openings[items][0][1])
				openings_offset_aux.append(myDict_openings[items][0][1]-myDict_compartments[f'Comp_{comp_id}'][0][1])
			if myDict_openings[items][0][0] == myDict_openings[items][1][0] and myDict_openings[items][0][0] == myDict_compartments[f'Comp_{comp_id}'][1][0]:
				facade.append('RIGHT')
				h_width.append(myDict_openings[items][1][1]-myDict_openings[items][0][1])
				openings_offset_aux.append(myDict_openings[items][0][1]-myDict_compartments[f'Comp_{comp_id}'][0][1])


	openings_offset = openings_offset_aux


	i = 0
	while i < len(ID_comp_vent_int):
		for items in myDict_openings_int:
			if myDict_compartments['Comp_'+str(ID_comp_vent_int[i][0])][1][0] == myDict_compartments['Comp_'+str(ID_comp_vent_int[i][1])][0][0]:
				facade_int.append('RIGHT')
				h_width_int.append(myDict_openings_int[items][1][1]-myDict_openings_int[items][0][1])
				openings_offset_int_aux.append(myDict_openings_int[items][0][1]-myDict_compartments['Comp_'+str(ID_comp_vent_int[i][0])][0][1])
			if myDict_compartments['Comp_'+str(ID_comp_vent_int[i][0])][0][0] == myDict_compartments['Comp_'+str(ID_comp_vent_int[i][1])][1][0]:
				facade_int.append('LEFT')
				h_width_int.append(myDict_openings_int[items][1][1]-myDict_openings_int[items][0][1])
				openings_offset_int_aux.append(myDict_openings_int[items][0][1]-myDict_compartments['Comp_'+str(ID_comp_vent_int[i][0])][0][1])
			if myDict_compartments['Comp_'+str(ID_comp_vent_int[i][0])][1][1] == myDict_compartments['Comp_'+str(ID_comp_vent_int[i][1])][0][1]:
				facade_int.append('REAR')
				h_width_int.append(myDict_openings_int[items][1][0]-myDict_openings_int[items][0][0])
				openings_offset_int_aux.append(myDict_openings_int[items][0][0]-myDict_compartments['Comp_'+str(ID_comp_vent_int[i][0])][0][0])
			if myDict_compartments['Comp_'+str(ID_comp_vent_int[i][0])][0][1] == myDict_compartments['Comp_'+str(ID_comp_vent_int[i][1])][1][1]:
				facade_int.append('FRONT')
				h_width_int.append(myDict_openings_int[items][1][0]-myDict_openings_int[items][0][0])
				openings_offset_int_aux.append(myDict_openings_int[items][0][0]-myDict_compartments['Comp_'+str(ID_comp_vent_int[i][0])][0][0])
		i=i+1

	openings_offset_int = openings_offset_int_aux


	#Skylights in the roof of only two rows
	area_floor = []
	area_aber_hor = []
	area_aber_hor_each = []
	aber_hor_length = []
	aber_hor_depth = []
	hor_op_spacing_across_depth = []
	hor_op_spacing_across_length = []
	hor_opening_coord_1 = []
	hor_opening_coord_2 = []
	myDict_openings_hor = {}


	if n_vent_hor > 0:
		for i in range(number_portal_frames):
			area_floor.append((myDict_compartments[f'Comp_{i+1}'][1][0]-myDict_compartments[f'Comp_{i+1}'][0][0]) * (myDict_compartments[f'Comp_{i+1}'][1][1]-myDict_compartments[f'Comp_{i+1}'][0][1]))
			area_aber_hor.append(area_floor[i] * Skylight_factor)
			area_aber_hor_each.append(area_aber_hor[i]/n_vent_hor)

			#Rectangular openings
			if area_aber_hor_each[i] > 2.0:
				aber_hor_length.append(area_aber_hor_each[i]/2.0)
				aber_hor_depth.append(2.0)
			elif area_aber_hor_each[i] > 1.5:
					aber_hor_length.append(area_aber_hor_each[i]/1.5)
					aber_hor_depth.append(1.5)
			elif area_aber_hor_each[i] > 1:
						aber_hor_length.append(area_aber_hor_each[i])
						aber_hor_depth.append(1.0)
			else:
				aber_hor_length.append(math.sqrt(area_aber_hor_each[i]))
				aber_hor_depth.append(aber_hor_length[i])


			hor_op_spacing_across_depth.append(((myDict_compartments[f'Comp_{i+1}'][1][1]-myDict_compartments[f'Comp_{i+1}'][0][1])-2*aber_hor_depth[i])/3)
			hor_op_spacing_across_length.append(((myDict_compartments[f'Comp_{i+1}'][1][0]-myDict_compartments[f'Comp_{i+1}'][0][0])-n_vent_hor*aber_hor_length[i]/2.0)/(n_vent_hor/2.0+1))
			
			hor_opening_coord_1.append([(hor_op_spacing_across_length[i], hor_op_spacing_across_depth[i], myDict_compartments[f'Comp_{i+1}'][1][2]), (hor_op_spacing_across_length[i] + aber_hor_length[i], hor_op_spacing_across_depth[i] + aber_hor_depth[i], myDict_compartments[f'Comp_{i+1}'][1][2])]) # 1ª abertura na fila 1
			hor_opening_coord_2.append([(hor_op_spacing_across_length[i], hor_op_spacing_across_depth[i]*2 + aber_hor_depth[i], myDict_compartments[f'Comp_{i+1}'][1][2]), (hor_op_spacing_across_length[i] + aber_hor_length[i], hor_op_spacing_across_depth[i]*2 + aber_hor_depth[i]*2, myDict_compartments[f'Comp_{i+1}'][1][2])]) # 1ª abertura na fila 2

			myDict_openings_hor[f'Hor_open_comp_{i+1}'] = {"hor_open_1": hor_opening_coord_1[i], "hor_open_2": hor_opening_coord_2[i]} 


			for j in range (2, int(n_vent_hor), 2):
				k = j//2
				myDict_openings_hor[f'Hor_open_comp_{i+1}']["hor_open_"+str(j+1)] = [(hor_op_spacing_across_length[i]*(k+1)+aber_hor_length[i]*k, hor_op_spacing_across_depth[i], myDict_compartments['Comp_'+str(i+1)][1][2]), (hor_op_spacing_across_length[i]*(k+1)+aber_hor_length[i]*(k+1), hor_op_spacing_across_depth[i] + aber_hor_depth[i], myDict_compartments['Comp_'+str(i+1)][1][2])]
				myDict_openings_hor[f'Hor_open_comp_{i+1}']["hor_open_"+str(j+2)] = [(hor_op_spacing_across_length[i]*(k+1)+aber_hor_length[i]*k, hor_op_spacing_across_depth[i]*2 + aber_hor_depth[i], myDict_compartments['Comp_'+str(i+1)][1][2]), (hor_op_spacing_across_length[i]*(k+1)+aber_hor_length[i]*(k+1), hor_op_spacing_across_depth[i]*2 + aber_hor_depth[i]*2, myDict_compartments['Comp_'+str(i+1)][1][2])]


	#code lines for CFAST
	try:
		with open(input_file, 'w') as fout:
			fout.write(f"&HEAD VERSION = {CFAST_VERSION}, TITLE = 'CFAST Simulation' /\n\n")
			
			fout.write("!! Scenario Configuration\n")
			fout.write(
				f"&TIME SIMULATION = {time_simulation:.0f} PRINT = 60 SMOKEVIEW = 15 SPREADSHEET = 30 /\n"
				f"&INIT PRESSURE = 101325 RELATIVE_HUMIDITY = 50 INTERIOR_TEMPERATURE = 20 EXTERIOR_TEMPERATURE = 20 /\n\n"
				)

			fout.write("!! Material Properties\n")
			write_matl(fout, 'MAT_CEILING', 'Mat ceiling', ceiling_conductivity, ceiling_mass_density, ceiling_specific_heat, ceiling_thickness, ceiling_emissivity)
			write_matl(fout, 'MAT_WALL', 'Mat wall', wall_conductivity, wall_mass_density, wall_specific_heat, wall_thickness, wall_emissivity)
			write_matl(fout, 'MAT_FLOOR', 'Mat floor',floor_conductivity, floor_mass_density, floor_specific_heat, floor_thickness, floor_emissivity)
			fout.write("\n")

			fout.write("!! Compartments\n")
			for i in range (number_portal_frames):
				comp_id= i + 1
				write_compartment(fout, comp_id, myDict_compartments[f'Comp_{comp_id}'], (ceiling_thickness, wall_thickness, floor_thickness))
			fout.write("\n")

			fout.write("!! Wall Vents\n")
			for idx in range (n_opening):
				write_wall_vent(fout, idx + 1, ID_compartment[idx], myDict_openings[f'open_{idx+1}'], h_width[idx], facade[idx], openings_offset[idx])
			fout.write("\n")

			fout.write("!! Internal Wall Vents\n")
			for j in range(n_opening_int):
				idx= n_opening + j + 1
				compA, compB = ID_comp_vent_int[j]
				write_wall_vent(fout, idx, f'{compA},{compB}', myDict_openings_int[f'open_int_{j+1}'], h_width_int[idx], facade_int[idx], openings_offset_int[idx])
			fout.write("\n")


			fout.write("!! Ceiling and Floor Vents\n")

			for k in range(number_portal_frames):
				for j in range(n_vent_hor):
					idx = k * n_vent_hor + j + 1
					coord = (
					(myDict_openings_hor[f'Hor_open_comp_{k+1}'][f'hor_open_{j+1}'][0][0] +
					 myDict_openings_hor[f'Hor_open_comp_{k+1}'][f'hor_open_{j+1}'][1][0]) / 2,
					(myDict_openings_hor[f'Hor_open_comp_{k+1}'][f'hor_open_{j+1}'][0][1] +
					 myDict_openings_hor[f'Hor_open_comp_{k+1}'][f'hor_open_{j+1}'][1][1]) / 2,
					myDict_compartments[f'Comp_{k+1}'][1][2]
					)
					write_ceiling_vent(fout, idx, k+1, area_aber_hor_each[k],coord)

			fout.write("\n")


			fout.write("!! Fires\n")
			fout.write(f"&FIRE ID = 'New Fire 2'  COMP_ID = 'Comp {f_compartimento}', FIRE_ID = 'New Fire 3'  LOCATION = {f_location_x:.2f}, {f_location_y:.2f} /\n")
			fout.write(f"&CHEM ID = 'New Fire 3' CARBON = {A_carbon:.2f} CHLORINE = {A_chlorine:.2f} HYDROGEN = {A_hydrogen:.2f} NITROGEN = {A_nitrogen:.2f} OXYGEN = {A_oxigen:.2f} HEAT_OF_COMBUSTION = {HC:.0f} RADIATIVE_FRACTION = {Radiative_fraction:.2f} /\n")
			write_fire_tables(fout, time_t1, time_t2, max_HRR,alpha_time, f_source_height, f_area, (CO_Y, ST_Y, HCN_Y, HCL_Y), time_simulation, max_f_time)
			fout.write("\n")

			fout.write("!! Devices\n")
			x0, y0, z0 = myDict_compartments[f'Comp_{f_compartimento}'][0]
			for j in range (5):
				y= y0 + 0.25 * j * Length_i
				# Heat detectors on elements
				for i in range (5):
					# Heat detectors on the columns (left & right)
					z = 0.1 if i == 0 else z0 + 0.25 * i * Height_i
					x_left = x0 + 0.02
					x_right = x0 + span_i - 0.02
					for side, x_pos in zip(['L', 'R'], [x_left, x_right]):
						fout.write(f"&DEVC ID = 'HeatDetector_column_{side}_{i}_{j}' COMP_ID = 'Comp {f_compartimento}' LOCATION = {x_pos:.2f}, {y:.2f}, {z:.3f} TYPE = 'HEAT_DETECTOR' SETPOINT = 60, RTI = 404 /\n")
					
					# Heat detectors on the roof
					if i==0 or i==4:
						continue
					x = x0 + 0.25 * i * span_i
					fout.write(f"&DEVC ID = 'HeatDetector_roof_{i}_{j}' COMP_ID = 'Comp {f_compartimento}' LOCATION = {x:.3f}, {y:.3f}, {Height_i:.3f} TYPE = 'HEAT_DETECTOR' SETPOINT = 60, RTI = 404 /\n")
	
			# Heat detectors on the fire sources
			fout.write(f"&DEVC ID = 'HeatDetector_top_fire_source' COMP_ID = 'Comp {f_compartimento}' LOCATION = {f_location_x:.3f}, {f_location_y:.3f}, {Height_i:.3f} TYPE = 'HEAT_DETECTOR' SETPOINT = 60, RTI = 404 /\n")
			
			fout.write("\n")


			fout.write("!! Visualizations\n")
			fout.write(f"&SLCF COMP_ID = 'Comp {f_compartimento}' DOMAIN = '2-D'  POSITION = {f_location_x:.3f}, PLANE = 'X' /\n"
						f"&SLCF COMP_ID = 'Comp {f_compartimento}' DOMAIN = '2-D'  POSITION = {f_location_y:.3f}, PLANE = 'Y' /\n")
			
			for key, corners in myDict_compartments.items():
				cid = key.split('_')[1]
				(x0, y0, _), (x1, y1, _) = corners
				if cid != f_compartimento:
					if x0 < f_location_x < x1:
						pos = f_location_x - x0
						fout.write(f"&SLCF COMP_ID = 'Comp {cid}' DOMAIN = '2-D' POSITION = {pos:.3f}, PLANE = 'X' /\n")
					if y0 < f_location_y < y1:
						pos = f_location_y - y0
						fout.write(f"&SLCF COMP_ID = 'Comp {cid}' DOMAIN = '2-D' POSITION = {pos:.3f}, PLANE = 'Y' /\n")

			fout.write("&TAIL /\n")


		# Run CFAST on the input file and wait for it to finish
		process = run_single_simulation(input_file)
		process.wait()
		completed += 1
		print(f"Completed simulation {iteration+1} ({completed}/{total_simulations})")

		# Verify .sf files were generated
		if check_simulation_completed(iteration, target_dir):	
			Save7zFile(target_dir, output_file_name_no_ext, iteration)
			SaveChartResults(target_dir, output_file_name_no_ext, time_simulation, Fire_RR)
		else:
			print(f"Simulation {iteration+1} did not complete successfully; .sf files are missing.")
	
	except IOError as e:
		print(f"Failed to write CFAST input: {e}")
	except Exception as e:
		print(f"Error running CFAST: {e}")

print ("All simulations completed successfully.")
	