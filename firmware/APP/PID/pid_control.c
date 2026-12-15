#include "pid_control.h"


float Balance_K = 2.0; //2.0
float Velocity_K = 1.35;//1.35
float Turn_K = 1.0; //1.0



//下面的pid为了好调,都放到100倍了
//The PID below has been increased to 100 times for easy tuning

//直立环PD控制参数
//Vertical loop PD control parameters
float Balance_Kp =9600;//范围0-288  Range 0-288
float Balance_Kd =75; //范围0-2  Range 0-2

//速度环PI控制参数
//PI control parameters for speed loop
float Velocity_Kp=6000; //范围0-72 6000  Range 0-72 6000
float Velocity_Ki=30;  //kp/200  30

//转向环PD控制参数
//Steering ring PD control parameters
float Turn_Kp=1400; //这个根据自 己的需求调，只是平衡可以不调,和旋转速度有关 This can be adjusted according to one's own needs, but the balance can be left unadjusted, depending on the rotation speed
float Turn_Kd=30; //范围 0-2  Range 0-2

//前进速度
//Forward speed
float Car_Target_Velocity=0; //0-10
//旋转速度
//Rotation speed
float Car_Turn_Amplitude_speed=0; //0-60

/**************************************************************************
Function: Absolute value function 
Input   : a：Number to be converted
Output  : unsigned int
函数功能：绝对值函数
入口参数：a：需要计算绝对值的数
返回  值：无符号整型
**************************************************************************/	
int myabs(int a)
{ 		   
	int temp;
	if(a<0)  temp=-a;  
	else temp=a; 
	return temp;
}


/**************************************************************************
Function: Vertical PD control
Input   : Angle:angle；Gyro：angular velocity
Output  : balance：Vertical control PWM
函数功能：直立PD控制
入口参数：Angle:角度；Gyro：角速度
返回  值：balance：直立控制PWM
**************************************************************************/	
// Low-pass on the gyro for the D term only: 10 Hz at the 5 ms loop. With the
// Jetson on, the D term drove an 18.5 Hz shake (gearbox play, flex); this cuts
// it 0.43x there while keeping full damping for the 1-3 Hz rocking.
#define BALANCE_GYRO_LPF 0.24f
int Balance_PD(float Angle,float Gyro)
{
   float Angle_bias,Gyro_bias;
	 static float Gyro_Filtered;
	 int balance;
	 Gyro_Filtered += BALANCE_GYRO_LPF*(Gyro-Gyro_Filtered);
	 Angle_bias=Mid_Angle-Angle;                       				//求出平衡的角度中值 和机械相关 Find the median angle and mechanical correlation for equilibrium
	 Gyro_bias=0-Gyro_Filtered;
	 balance=-Balance_Kp/100*Angle_bias-Gyro_bias*Balance_Kd/100; //计算平衡控制的电机PWM  PD控制   kp是P系数 kd是D系数  Calculate the motor PWM PD control for balance control kp is the P coefficient kd is the D coefficient
	
	if(mode == Weight_M)
		balance = balance*Balance_K;//负重 Load bearing
	
	 return balance;
}


/**************************************************************************
Function: Speed PI control
Input   : encoder_left：Left wheel encoder reading；encoder_right：Right wheel encoder reading
Output  : Speed control PWM
函数功能：速度控制PWM
入口参数：encoder_left：左轮编码器读数；encoder_right：右轮编码器读数
返回  值：速度控制PWM
**************************************************************************/
//修改前进后退速度，请修改Target_Velocity，比如，改成60
// To change the forward and backward speed, please modify Target_Velocity, for example, change it to 60
int Velocity_PI(int encoder_left,int encoder_right)
{  
    static float velocity,Encoder_Least,Encoder_bias,Movement;
	  static float Encoder_Integral;
	  //================遥控前进后退部分 Remote control forward and backward part====================// 
									       	
		if(g_newcarstate==enRUN || g_newcarstate==enps2Fleft || g_newcarstate==enps2Fright)    	Movement=Car_Target_Velocity;	  //遥控前进信号 Remote control forward signal
		else if(g_newcarstate==enBACK || g_newcarstate==enps2Bleft || g_newcarstate==enps2Bright)	Movement=-Car_Target_Velocity;  //遥控后退信号 Remote control reverse signal

		else if(g_newcarstate==enAvoid)  Movement=-10; //超声波躲避信号 使用固定速度运行 Ultrasonic evasion signal operates at a fixed speed
		else if(g_newcarstate==enFollow)  Movement=10; //超声波跟随信号 Ultrasonic wave follows the signal
		else if(g_newcarstate==enVELOCITY)  Movement=UltraGuard_Limit(DriveCmd_CmdSpeed())*DRIVE_MM_S_TO_COUNTS; //Jetson command (APP/drive_cmd.c, 0 when not driving), forward speed capped by the ultrasonic (APP/ultra_guard.c), not Move_X

		else
				Movement=Move_X;
	
		
   //================速度PI控制器 Speed ??PI controller=====================//	
		Encoder_Least =0-(encoder_left+encoder_right);                    //获取最新速度偏差=目标速度（此处为零）-测量速度（左右编码器之和） //Obtain the latest speed deviation=target speed (here zero) - measured speed (sum of left and right encoders)
		Encoder_bias *= 0.84;		                                          //一阶低通滤波器      //First order low-pass filter
		Encoder_bias += Encoder_Least*0.16;	                              //一阶低通滤波器，减缓速度变化 //First order low-pass filter to slow down speed changes
		Encoder_Integral +=Encoder_bias;                                  //积分出位移 积分时间：5ms //Integral offset time: 5ms
		Encoder_Integral=Encoder_Integral+Movement;                       //接收遥控器数据，控制前进后退 //Receive remote control data and control forward and backward movement
		// Clamp 10000 (was 8000). Holding a speed takes about Velocity_Kp/Velocity_Ki = 200 x the
		// encoder sum here, so 8000 was full at 0.60-0.65 m/s and the robot surged above that
		// (follow logs of 2026-12-14; docs/2026-12-14-how-fast.md). Below 8000 nothing changes.
		if(Encoder_Integral>10000)  	Encoder_Integral=10000;           //积分限幅 //Integral limit
		if(Encoder_Integral<-10000)	  Encoder_Integral=-10000;          //积分限幅	 //Integral limit
		velocity=-Encoder_bias*Velocity_Kp/100-Encoder_Integral*Velocity_Ki/100;     //速度控制	//Speed control
		
		if(Turn_Off(Angle_Balance,battery)==1) Encoder_Integral=0;//电机关闭后清除积分 //Clear points after motor shutdown

		if(mode == Weight_M)
			velocity = velocity*Velocity_K;//负重 Load bearing
		
	  return velocity;
} 



/**************************************************************************
Function: Turn control
Input   : Z-axis angular velocity
Output  : Turn control PWM
函数功能：转向控制
入口参数：Z轴陀螺仪
返回  值：转向控制PWM
**************************************************************************/
float myTurn_Kd = 0;
int Turn_PD(float gyro)
{
	 static float Turn_Target,turn_PWM; 
	 float Kp=Turn_Kp,Kd;			//修改转向速度，请修改Turn_Amplitude即可 To modify the steering speed, please modify Turn_Smplitude
	//Jetson command: turn-rate loop on the gyro (APP/drive_cmd.c) instead of a fixed push
	if(g_newcarstate==enVELOCITY)
		return DriveCmd_TurnPush(gyro, Turn_Off(Angle_Balance,battery));
	//===================遥控左右旋转部分 Remote control left and right rotation part=================//
	if(g_newcarstate==enLEFT || g_newcarstate==enps2Fleft || g_newcarstate==enps2Bleft)	        Turn_Target=-Car_Turn_Amplitude_speed;
	else if(g_newcarstate==enRIGHT || g_newcarstate==enps2Fright || g_newcarstate==enps2Bright)	  Turn_Target=Car_Turn_Amplitude_speed;

	//左旋右旋固定速度跑 Left turn, right turn, fixed speed running
	else if(g_newcarstate == enTLEFT) Turn_Target=-50;
	else if(g_newcarstate == enTRIGHT) Turn_Target=50;
	else
	{
		Turn_Target=0; 
	}
	
	//如果是遥控走直线 If it is remote control walking in a straight line
	if(g_newcarstate==enRUN || g_newcarstate==enBACK )
	{
		Kd=Turn_Kd;
	}
	else Kd=myTurn_Kd;
	

  //===================转向PD控制器 Turn to PD controller=================//
	 turn_PWM=Turn_Target*Kp/100+gyro*Kd/100+Move_Z; //结合Z轴陀螺仪进行PD控制  Combining Z-axis gyroscope for PD control
	
	if(mode == Weight_M)
		turn_PWM = turn_PWM*Turn_K;//负重参数 Load bearing parameters
	
	 return turn_PWM;								 				 //转向环PWM右转为正，左转为负 Steering ring PWM: Right turn is positive, left turn is negative
}




