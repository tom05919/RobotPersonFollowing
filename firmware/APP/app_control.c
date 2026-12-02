#include "app_control.h"


static u16 intstop_time =0 ;
float battery = 12;//初始状态处于满电 12v The initial state is fully charged 12v
u8 ccd_conut = 0;



//外部中断做延迟 至少10ms的延迟 此方法比delay准确
//External interrupt delay at least 10ms This method is more accurate than delay
void delay_time_int(u16 time)
{
	intstop_time = time*2; //要*5就是最终时间 //*5 is the final time
//	while(intstop_time); 
}


void set_time_int(u16 time)
{
	intstop_time = time; 
}

//返回时间 Return time
u16 get_time_int(void)
{
	return intstop_time;
}


/* ---- Telemetry ----------------------------------------------------------
 * Every TELEMETRY_EVERY ticks of the 5 ms loop, one CSV line goes out on
 * USART1 (the USB-C port), e.g. "T,1234,1,0,-152,...". Record it on the Mac
 * with tools/log_robot.py; jetson/link.py names the columns. 0 turns it off.
 * Lines are sent by interrupt so the control loop never waits; if the
 * previous line is still going out, this one is skipped (gaps in tick).
 * Column 19 is the ultrasonic distance (g_distance, mm). TIM6 pings it
 * every 10 ms and it keeps its last reading when no echo comes back.
 * Column 20 is the ultrasonic safety stop's state (UltraState, APP/ultra_guard.h):
 * 0 off, 1 clear, 2 slowing, 3 stopped, 4 stale. */
#define TELEMETRY_EVERY 1	// every 5 ms tick = 200 lines/s, about half the 230400 baud link

/* CPU cycle counter (72 per microsecond), started on first use. */
static u32 Cycle_Count(void)
{
	if(!(DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk))
	{
		CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
		DWT->CYCCNT = 0;
		DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
	}
	return DWT->CYCCNT;
}

static void Telemetry_Send(u32 tick, u8 motors_off, int encoder_left, int encoder_right,
                           int balance_pwm, int velocity_pwm, int turn_pwm, u32 latency_us)
{
	char line[128];
	int len = snprintf(line, sizeof(line), "T,%lu,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%lu,%d,%d,%d,%lu,%d\r\n",
		(unsigned long)tick, (int)g_newcarstate, motors_off,
		(int)(Angle_Balance*100), (int)Gyro_Balance, (int)Gyro_Turn,
		encoder_left, encoder_right, balance_pwm, velocity_pwm, turn_pwm,
		Motor_Left, Motor_Right, (int)(battery*1000), (unsigned long)latency_us,
		DriveCmd_CmdSpeed(), DriveCmd_CmdTurn(), DriveCmd_Latched(),
		(unsigned long)g_distance,    // ultrasonic, mm (0 = no sensor or no echo yet)
		(int)UltraGuard_State());     // ultrasonic safety stop (APP/ultra_guard.h)
	if(len > 0 && len < (int)sizeof(line))
		USART1_Send_Nonblocking(line, len);
}

#ifdef MOTOR_TEST
/* ---- Motor test (only in `make flash-motor-test`, not the normal build) --
 * Measures the motors for the simulation. Lift the robot so both wheels spin
 * freely, switch the power on, press KEY1 twice. 2 s later both wheels run
 * these steps with raw PWM (out of 2880, no dead-zone add), forward, then the
 * same backward: about 57 s. Every 5 ms tick sends
 * "M,tick,phase,pwm,encoder_left,encoder_right,battery_mv", phase 0 = waiting
 * for KEY1 (or battery under 9.6 V), 1 = running, 2 = done. The encoder counts
 * in a line come from the PWM in the line before. Record with
 * tools/motor_test.py. Emergency stop: the power switch. */
static const struct { int16_t pwm; uint16_t ticks; } Motor_Steps[] = {
	{0, 400},                                            // 2 s to get hands clear
	{300, 120}, {600, 120}, {900, 120}, {1100, 120}, {1200, 120}, {1300, 120},
	{1400, 120}, {1500, 120}, {1600, 120}, {1800, 120}, {2000, 120}, {2200, 120},
	{2400, 120}, {2600, 120}, {2880, 120},               // up: speed vs PWM
	{2600, 120}, {2400, 120}, {2200, 120}, {2000, 120}, {1800, 120}, {1600, 120},
	{1500, 120}, {1400, 120}, {1300, 120}, {1200, 120}, {1100, 120}, {900, 120},
	{600, 120}, {300, 120},                              // down: where it stalls
	{0, 300},                                            // coast down: friction
	{2600, 200}, {0, 300}, {1800, 200}, {0, 300}, {1300, 200}, {0, 300},  // spin-ups: inertia
};

static void Motor_Test(int encoder_left, int encoder_right)
{
	static u32 tick = 0, t = 0;   // t = ticks since the test started
	u32 i, k, pass = 0;
	u8 phase = 0;
	int pwm = 0, len;
	char line[64];

	for(i = 0; i < sizeof(Motor_Steps)/sizeof(Motor_Steps[0]); i++)
		pass += Motor_Steps[i].ticks;
	if(Stop_Flag == 0 && battery >= 9.6f)
	{
		phase = t < 2*pass ? 1 : 2;
		if(phase == 1)
		{
			for(i = 0, k = t % pass; k >= Motor_Steps[i].ticks; i++)
				k -= Motor_Steps[i].ticks;
			pwm = t < pass ? Motor_Steps[i].pwm : -Motor_Steps[i].pwm;
			t++;
		}
	}
	Set_Pwm(pwm, pwm);

	tick++;
	len = snprintf(line, sizeof(line), "M,%lu,%d,%d,%d,%d,%d\r\n", (unsigned long)tick,
	               phase, pwm, encoder_left, encoder_right, (int)(battery*1000));
	if(len > 0 && len < (int)sizeof(line))
		USART1_Send_Nonblocking(line, len);   // ~33 chars = 2.9 ms of the 5 ms tick
}
#endif

//中断回调函数 Interrupt callback function
void HAL_GPIO_EXTI_Callback(uint16_t GPIO_Pin)
{
	int Encoder_Left,Encoder_Right;             					//左右编码器的脉冲计数 Pulse counting of left and right encoders
	int Balance_Pwm,Velocity_Pwm,Turn_Pwm;		  					//平衡环PWM变量，速度环PWM变量，转向环PWM变 Balance loop PWM variable, speed loop PWM variable, steering loop PWM variable
	static u32 tick = 0;          // 5 ms ticks since power-up (telemetry)
	u32 start;                    // cycle count at interrupt entry (telemetry)
	u8 motors_off;

  // 检查是否发生中断事件  Check if any interruption events have occurred
	if(GPIO_Pin == MPU6050_Int_Pin)
	{
		start = Cycle_Count();

		if(intstop_time>0)
		{
				intstop_time --;
		}
		 

		if(mode == Line_Track || mode == Diff_Line_track)
		{
			Set_IRtrack_speed(); //红外巡线速度 Infrared line patrol speed
		}
		else if(mode == CCD_Mode)
		{
			ccd_conut++;
			if(ccd_conut >4)//25ms
			{
				ccd_conut=0;
				Set_CCDtrack_speed(); //CCD巡线速度 CCD patrol speed
				CCDShowBuf = CCD_Get_ADC_128X32(); //显示图像  Display image
				deal_data_ccd();//获取中值 Get median
			}
		}
		else if (mode == ElE_Mode)
		{
			getEleData();
			Set_eletrack_speed(); //电磁巡线速度 Electromagnetic patrol speed
		}
		
		else if (mode == K210_Line)//k210巡线 K210 patrol line
		{
			Set_K210track_speed();
		}
		else if(mode == K210_Follow)
		{
			APP_K210X_Y_Follow_PID();//k210颜色跟随 K210 Color Follow
		}
		else if(mode == LiDar_Line)
		{
			LiDar_Straight(); //雷达巡墙边 Radar patrol wall
		}
		else if(mode == LiDar_wall_Line)
		{
			LiDar_Straight_wall(); //雷达沿着墙边走 The radar is walking along the wall
		}
		else if(mode == LiDar_aralm) //雷达警卫 Radar Guard
		{
			Get_DIS_Group();
		}
		
		
		

		Get_Angle(GET_Angle_Way);                     			//更新姿态，5ms一次，更高的采样频率可以改善卡尔曼滤波和互补滤波的效果  //Updating the posture once every 5ms, a higher sampling frequency can improve the effectiveness of Kalman filtering and complementary filtering
		Encoder_Left=Read_Encoder(MOTOR_ID_ML);            					//读取左轮编码器的值，前进为正，后退为负   //Read the value of the left wheel encoder, forward is positive, backward is negative
		Encoder_Right=-Read_Encoder(MOTOR_ID_MR);           					//读取右轮编码器的值，前进为正，后退为负   //Read the value of the right wheel encoder, forward is positive, backward is negative
		Get_Velocity_Form_Encoder(Encoder_Left,Encoder_Right); //获取速度 Obtain speed

#ifdef MOTOR_TEST
		Motor_Test(Encoder_Left, Encoder_Right);	// the test build drives the wheels instead of balancing
		return;
#endif


		//Jetson speed/turn commands (APP/drive_cmd.c): drive while packets arrive, stop 0.3 s after the last.
		//Set every tick, not only on the first packet: Protocol() can set a key's state late, after a stream began.
		if(DriveCmd_Tick() == DRIVE_EXIT && g_newcarstate == enVELOCITY)
			g_newcarstate = enSTOP;
		if(DriveCmd_Active())
			g_newcarstate = enVELOCITY;
		UltraGuard_Tick();	//ultrasonic safety stop: caps the Jetson's forward speed in Velocity_PI (APP/ultra_guard.c)

		Balance_Pwm=Balance_PD(Angle_Balance,Gyro_Balance);    //平衡PID控制 Gyro_Balance平衡角速度极性：前倾为正，后倾为负   //Balance PID control gyro balance angular velocity polarity: forward tilt is positive, backward tilt is negative
		Velocity_Pwm=Velocity_PI(Encoder_Left,Encoder_Right);  //速度环PID控制	记住，速度反馈是正反馈   //Speed loop PID control. Remember, speed feedback is positive feedback
			


		//转向环PID控制  Steering loop PID control
		if(mode == Line_Track || mode == Diff_Line_track)//四路巡线 Four Route Patrol 高难度巡线 High-difficulty line patrol
		{
			Turn_Pwm=Turn_IRTrack_PD(Gyro_Turn);
		}
		else if(mode == CCD_Mode) //CCD巡线 CCD patrol line
		{
			Turn_Pwm=Turn_CCD_PD(Gyro_Turn);
		}
		else if(mode == ElE_Mode) //电磁巡线 Electromagnetic patrol line
		{
			Turn_Pwm=Turn_ELE_PD(Gyro_Turn);
		}
		else if (mode == K210_Line)
		{
			Turn_Pwm=Turn_K210_PD(Gyro_Turn);		
		}
		else

		{
			Turn_Pwm=Turn_PD(Gyro_Turn);
		}
																
	
		

		Motor_Left=Balance_Pwm+Velocity_Pwm+Turn_Pwm;       //计算左轮电机最终PWM Calculate the final PWM of the left wheel motor
		Motor_Right=Balance_Pwm+Velocity_Pwm-Turn_Pwm;      //计算右轮电机最终PWM Calculate the final PWM of the right wheel motor
															//PWM值正数使小车前进，负数使小车后退 Interrupt callback function

		//滤掉死区
		Motor_Left = PWM_Ignore(Motor_Left);
		Motor_Right = PWM_Ignore(Motor_Right);

		//PWM限幅 PWM limiting
		Motor_Left=PWM_Limit(Motor_Left,2600,-2600); //25khz->2592
		Motor_Right=PWM_Limit(Motor_Right,2600,-2600);
		
		//只有正常模式下检测小车的拿去和放下(姿态检测) Only in normal mode can the detection of the taking and lowering of the car be carried out (posture detection)
		if(mode == Normal)
		{
			if(Pick_Up(Acceleration_Z,Angle_Balance,Encoder_Left,Encoder_Right))//检查是否小车被拿起 Check if the car has been picked up
				Stop_Flag=1;	                           					//如果被拿起就关闭电机 If picked up, turn off the motor
			if(Put_Down(Angle_Balance,Encoder_Left,Encoder_Right))//检查是否小车被放下 Check if the car has been lowered
				Stop_Flag=0;	                           					//如果被放下就启动电机 If it is put down, start the motor
		}

		motors_off = Turn_Off(Angle_Balance,battery);
		if(motors_off==0)     					//如果不存在异常 		If there are no abnormalities
			Set_Pwm(Motor_Left,Motor_Right);         					//赋值给PWM寄存器 	Assign to PWM register

		tick++;
		if(TELEMETRY_EVERY && tick % TELEMETRY_EVERY == 0)
			Telemetry_Send(tick, motors_off, Encoder_Left, Encoder_Right,
			               Balance_Pwm, Velocity_Pwm, Turn_Pwm,
			               (Cycle_Count() - start) / (SystemCoreClock / 1000000));
   }
	
}


/**************************************************************************
Function: Get angle
Input   : way：The algorithm of getting angle 1：DMP  2：kalman  3：Complementary filtering
Output  : none
函数功能：获取角度
入口参数：way：获取角度的算法 1：DMP  2：卡尔曼 3：互补滤波
返回  值：无
**************************************************************************/	
void Get_Angle(u8 way)
{ 
	float gyro_x,gyro_y,accel_x,accel_y,accel_z;
	float Accel_Y,Accel_Z,Accel_X,Accel_Angle_x,Accel_Angle_y,Gyro_X,Gyro_Z,Gyro_Y;
	Temperature=Read_Temperature();      //读取MPU6050内置温度传感器数据，近似表示主板温度。 //Read the data from the MPU6050 built-in temperature sensor, which approximately represents the motherboard temperature.
	if(way==1)                           //DMP的读取在数据采集中断读取，严格遵循时序要求  //The reading of DMP is interrupted during data collection, strictly following the timing requirements
	{	
		Read_DMP();                      	 //读取加速度、角速度、倾角  //Read acceleration, angular velocity, and tilt angle
		Angle_Balance=Pitch;             	 //更新平衡倾角,前倾为正，后倾为负 //Update the balance tilt angle, with positive forward tilt and negative backward tilt
		Gyro_Balance=gyro[0];              //更新平衡角速度,前倾为正，后倾为负  //Update the balance angular velocity, with positive forward tilt and negative backward tilt
		Gyro_Turn=gyro[2];                 //更新转向角速度 //Update steering angular velocity
		Acceleration_Z=accel[2];           //更新Z轴加速度计 //Update Z-axis accelerometer
	}			
	else
	{
		Gyro_X=(I2C_ReadOneByte(devAddr,MPU6050_RA_GYRO_XOUT_H)<<8)+I2C_ReadOneByte(devAddr,MPU6050_RA_GYRO_XOUT_L);    //读取X轴陀螺仪 //Read X-axis gyroscope
		Gyro_Y=(I2C_ReadOneByte(devAddr,MPU6050_RA_GYRO_YOUT_H)<<8)+I2C_ReadOneByte(devAddr,MPU6050_RA_GYRO_YOUT_L);    //读取Y轴陀螺仪 //Read Y-axis gyroscope
		Gyro_Z=(I2C_ReadOneByte(devAddr,MPU6050_RA_GYRO_ZOUT_H)<<8)+I2C_ReadOneByte(devAddr,MPU6050_RA_GYRO_ZOUT_L);    //读取Z轴陀螺仪 //Read Z-axis gyroscope
		Accel_X=(I2C_ReadOneByte(devAddr,MPU6050_RA_ACCEL_XOUT_H)<<8)+I2C_ReadOneByte(devAddr,MPU6050_RA_ACCEL_XOUT_L); //读取X轴加速度计 //Read X-axis accelerometer
		Accel_Y=(I2C_ReadOneByte(devAddr,MPU6050_RA_ACCEL_YOUT_H)<<8)+I2C_ReadOneByte(devAddr,MPU6050_RA_ACCEL_YOUT_L); //读取X轴加速度计 //Read Y-axis accelerometer
		Accel_Z=(I2C_ReadOneByte(devAddr,MPU6050_RA_ACCEL_ZOUT_H)<<8)+I2C_ReadOneByte(devAddr,MPU6050_RA_ACCEL_ZOUT_L); //读取Z轴加速度计 //Read Z-axis accelerometer
		if(Gyro_X>32768)  Gyro_X-=65536;                 //数据类型转换  也可通过short强制类型转换 Data type conversion can also be enforced through short type conversion
		if(Gyro_Y>32768)  Gyro_Y-=65536;                 //数据类型转换  也可通过short强制类型转换 Data type conversion can also be enforced through short type conversion
		if(Gyro_Z>32768)  Gyro_Z-=65536;                 //数据类型转换 Data type conversion
		if(Accel_X>32768) Accel_X-=65536;                //数据类型转换 Data type conversion
		if(Accel_Y>32768) Accel_Y-=65536;                //数据类型转换 Data type conversion
		if(Accel_Z>32768) Accel_Z-=65536;                //数据类型转换 Data type conversion
		Gyro_Balance=-Gyro_X;                            //更新平衡角速度 Update balance angular velocity
		accel_x=Accel_X/1671.84;
		accel_y=Accel_Y/1671.84;
		accel_z=Accel_Z/1671.84;
		gyro_x=Gyro_X/939.8;                              //陀螺仪量程转换 Gyroscope range conversion
		gyro_y=Gyro_Y/939.8;                              //陀螺仪量程转换 Gyroscope range conversion
		if(GET_Angle_Way==2)		  	
		{
			 Pitch= KF_X(accel_y,accel_z,-gyro_x)/PI*180;//卡尔曼滤波 Kalman filtering 
			 Roll = KF_Y(accel_x,accel_z,gyro_y)/PI*180;
		}
		else if(GET_Angle_Way==3) 
		{  
				Accel_Angle_x = atan2(Accel_Y,Accel_Z)*180/PI; //用Accel_Y和accel_y的参数得出的角度是一样的，只是边长不同 The angle obtained using Accel_Y and its parameters is the same, only the side length is different
				Accel_Angle_y = atan2(Accel_X,Accel_Z)*180/PI;
			
			 Pitch = -Complementary_Filter_x(Accel_Angle_x,Gyro_X/16.4);//互补滤波 Complementary filtering
			 Roll = -Complementary_Filter_y(Accel_Angle_y,Gyro_Y/16.4);
		}
		Angle_Balance=Pitch;                              //更新平衡倾角    Update the balance tilt angle
		Gyro_Turn=Gyro_Z;                                 //更新转向角速度  Update steering angular velocity
		Acceleration_Z=Accel_Z;                           //更新Z轴加速度计 Update Z-axis accelerometer
	}

}

int Pick_Up(float Acceleration,float Angle,int encoder_left,int encoder_right)
{
	 static u16 flag,count0,count1,count2;
	 if(flag==0)                                                      //第一步  Step 1
	 {
			if(myabs(encoder_left)+myabs(encoder_right)<50)               //条件1，小车接近静止 Condition 1: The car is approaching a standstill
			count0++;
			else
			count0=0;
			if(count0>10)
			flag=1,count0=0;
	 }
	 if(flag==1)                                                      //进入第二步 Go to step 2
	 {
			if(++count1>200)       count1=0,flag=0;                       //超时不再等待2000ms，返回第一步 No more waiting for 2000ms after timeout, return to the first step
			if(Acceleration>22000&&(Angle>(-20+Mid_Angle))&&(Angle<(20+Mid_Angle)))   //条件2，小车是在0度附近被拿起 Condition 2, the car is picked up near 0 degrees
			flag=2; 
	 } 
	 if(flag==2)                                                       //第三步 Step 3
	 {
		  if(++count2>100)       count2=0,flag=0;                        //超时不再等待1000ms Timeout no longer waits 1000ms
	    if(myabs(encoder_left+encoder_right)>50)                       //条件3，小车的轮胎因为正反馈达到最大的转速    Condition 3: The tires of the car reach their maximum speed due to positive feedback
      {
				flag=0;                                                                                     
				return 1;                                                    //检测到小车被拿起 Detected the car being picked up
			}
	 }
	return 0;
}
/**************************************************************************
Function: Check whether the car is lowered
Input   : The angle of balance；Left encoder count；Right encoder count
Output  : 1：put down  0：No action
函数功能：检测小车是否被放下
入口参数：平衡角度；左编码器读数；右编码器读数
返回  值：1：小车放下   0：小车未放下
**************************************************************************/
int Put_Down(float Angle,int encoder_left,int encoder_right)
{
	 static u16 flag;//,count;
	 if(Stop_Flag==0)                     //防止误检    Prevent false positives   
			return 0;	                 
	 if(flag==0)                                               
	 {
			if(Angle>(-10+Mid_Angle)&&Angle<(10+Mid_Angle)&&encoder_left==0&&encoder_right==0) //条件1，小车是在0度附近的 Condition 1, the car is around 0 degrees
			flag=1; 
	 } 
	 if(flag==1)                                               
	 {
//		  if(++count>50)                     //超时不再等待 500ms  Timeout no longer waits 500ms
//		  {
//				count=0;flag=0;
//		  }
		 //增加灵敏性 Increase sensitivity
	    if((encoder_left>3&&encoder_left<40)||(encoder_right>3&&encoder_right<40)) //条件2，小车的轮胎在未上电的时候被人为转动  Condition 2: The tires of the car are manually rotated when not powered on
      {
				flag=0;
				return 1;                         //检测到小车被放下 Detected that the car has been lowered
			}
	 }
	return 0;
}





