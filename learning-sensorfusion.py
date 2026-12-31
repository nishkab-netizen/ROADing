import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df=pd.read_csv(r"C:\Users\Nishka Bisht\Desktop\COLLEGE\Project\different-sample-dataset-imu-and-gps.csv")

df['Timestamp'] = pd.to_datetime( df['Timestamp'], format='%H:%M:%S')

dt = 1.0                #dt refers to sampling frequency of gps & imu sensors. it is 1, as seen by observation

ax = df['Acc_X']
ay = df['Acc_Y']
az = df['Acc_Z']

df['Acc_Mag'] = np.sqrt(ax**2 + ay**2 + az**2)          #Acc_Mag is magnitude of acceleration

df['Roll'] = np.arctan2(ay, az)                         #Roll is the value of rolling acceleration in radians
df['Pitch'] = np.arctan2(-ax, np.sqrt(ay*ay + az*az))   #Pitch is the value of pitch acceleration in radians

df['Roll in dps'] = np.degrees(df['Roll'])
df['Pitch in dps'] = np.degrees(df['Pitch'])

#print(df[['Acc_Mag', 'Roll in dps', 'Pitch in dps']].head(10))
#print(df[['Acc_Mag', 'Roll in dps', 'Pitch in dps']].describe())

#till here i have got roll and pitch angles in dps by accelerometer.

gx = df['Gyro_X'].to_numpy()
gy = df['Gyro_Y'].to_numpy()
gz = df['Gyro_Z'].to_numpy()


gx = np.degrees(df['Gyro_X'])     #getting gx, gy, gz 
gy = np.degrees(df['Gyro_Y'])
gz = np.degrees(df['Gyro_Z'])

n = 8000                                       #8000 records in dataset

roll_gyro = np.zeros(n)                        #creating array of length = 8000
pitch_gyro = np.zeros(n)
yaw_gyro = np.zeros(n)

roll_gyro[0] = df['Roll in dps'].iloc[0]       #initializing first value of roll and pitch from accelerometer derived as we dont know the initial angle orientation of gyro
pitch_gyro[0] = df['Pitch in dps'].iloc[0]
yaw_gyro[0] = 0.0

for i in range(1, n):

    roll_gyro[i] = roll_gyro[i-1] + gx[i] * dt
    pitch_gyro[i] = pitch_gyro[i-1] + gy[i] * dt
    yaw_gyro[i] = yaw_gyro[i-1] + gz[i] * dt

df['Roll by Gyro'] = roll_gyro
df['Pitch by Gyro'] = pitch_gyro
df['Yaw by Gyro'] = yaw_gyro

##comparing gyro vs accelerometer derived values
#print(df[['Roll in dps', 'Roll by Gyro', 'Pitch in dps', 'Pitch by Gyro','Yaw by Gyro']].head(15))

##FILTER IMPLEMENTATION

tau = 4.0                       #where tau = time constant for filter
alpha = tau / (tau + dt)
print("Alpha:", alpha)

roll_fused = np.zeros(n)
pitch_fused = np.zeros(n)

roll_fused[0] = df['Roll in dps'].iloc[0]
pitch_fused[0] = df['Pitch in dps'].iloc[0]

for i in range(1, n):
    roll_pred = roll_fused[i-1] + gx[i] * dt            #this is predicted value, ie of gyro
    pitch_pred = pitch_fused[i-1] + gy[i] * dt

    roll_acc = df['Roll in dps'].iloc[i]                #this is actual value, ie from accelerometer
    pitch_acc = df['Pitch in dps'].iloc[i]

    roll_fused[i] = alpha * roll_pred + (1-alpha) * roll_acc        #ACTUAL SENSOR FUSION PART
    pitch_fused[i] = alpha * pitch_pred + (1-alpha) * pitch_acc

df['Roll_Fused'] = roll_fused
df['Pitch_Fused'] = pitch_fused

print(df[['Roll in dps', 'Roll by Gyro', 'Roll_Fused', 'Pitch in dps', 'Pitch by Gyro', 'Pitch_Fused']].head(15))

#PLOTTING
#FOR ROLL
time = np.arange(n) * dt

plt.figure(figsize=(14, 6))

plt.plot(time, df['Roll in dps'],
         label='Accelerometer',
         color='blue', alpha=0.6)

plt.plot(time, df['Roll_Fused'],
         label='Fused',
         color='red')

plt.xlabel('Time (seconds)')
plt.ylabel('Roll angle (degrees)')
plt.title('Roll: Accelerometer vs Fused')

plt.legend()
plt.grid()
plt.show()

#FOR PITCH
time = np.arange(n) * dt

plt.figure(figsize=(14, 6))

plt.plot(time, df['Pitch in dps'],
         label='Accelerometer',
         color='blue', alpha=0.6)

plt.plot(time, df['Pitch_Fused'],
         label='Fused',
         color='red')

plt.xlabel('Time (seconds)')
plt.ylabel('Pitch angle (degrees)')
plt.title('Pitch: Accelerometer vs Fused')

plt.legend()
plt.grid()
plt.show()