#include "app_mode.h"

uint8_t angle_max = 40;
Car_Mode mode = Normal;//Normal; //模式为正常


//Always Standard mode. Yahboom picked the mode by turning the wheels before the
//first KEY1 press; handling the robot (heavier with the Jetson) turned them
//enough to pick a line-following mode, which spins in place.
void Mode_select(void)
{
	OLED_Draw_Line("1.Standard Mode", 1, true, true);

	while(!Key1_State(1))
	{
		Read_Encoder(MOTOR_ID_ML);	//keep the counters at 0 while waiting, as before
		Read_Encoder(MOTOR_ID_MR);
		show_mode_oled();//oled显示模式 oled display mode

	}
	
	Set_Mid_Angle();//模式设置好后,设置机械中值 After setting the mode, set the mechanical median value
	Set_angle();//设置跌倒倾角 Set the inclination angle for falls
	Set_control_speed();//设置遥控的速度 Set the speed of the remote control


	Set_PID();//某些模式的需要特殊设置一下平衡pid Some modes require special settings for balancing PID

}



//根据模式设置机械中值 Set the mechanical median according to the mode
void Set_Mid_Angle(void)
{
	switch ((uint8_t)mode)
	{
		case Normal:
		case U_Follow:
		case U_Avoid:    		 	
		case Weight_M:  		 	
		case Line_Track:   		
		case PS2_Control:   	Mid_Angle = 0;  break;
		
		case CCD_Mode:   			Mid_Angle = 1;  break;
		case ElE_Mode:   			Mid_Angle = -4; break;
		
		case K210_QR:   			
		case K210_Line:  	 		
		case K210_Follow:
		case K210_SelfLearn:
		case K210_mnist:			Mid_Angle = -1; break;
		
		case LiDar_avoid:   	
		case LiDar_Follow:    
		case LiDar_aralm:   	
		case LiDar_Patrol:  	
		case LiDar_Line:
		case LiDar_wall_Line: 		Mid_Angle = 0;  break;
	}

}

//遥控的速度初始化
//Speed initialization of remote control
void Set_control_speed()
{
	if(mode == Normal || mode == Weight_M) //正常和负重模式都需要初始化该值  Both normal and load modes need to initialize this value
	{
		Car_Target_Velocity=30;
		Car_Turn_Amplitude_speed=18; // was 36: halved so a tap turns ~45 deg instead of ~90
	}
	else if(mode == PS2_Control)
	{
		Car_Target_Velocity = 30;
		Car_Turn_Amplitude_speed = 48;
	}

}

//设置跌倒的倾角
//Set the inclination angle for falls
void Set_angle(void)
{
	if((mode == Line_Track)||(mode == ElE_Mode))
	{
		angle_max = 16;
	}
	else if(mode == CCD_Mode)
	{
		angle_max = 25;
	}
	else if((mode == K210_QR)||(mode == K210_Line)||(mode == K210_Follow)||(mode == K210_SelfLearn)||(mode == K210_mnist))
	{
		angle_max = 30;
	}
	else
	{
		angle_max = 40;
	}

}


extern float Balance_Kp,Balance_Kd,Velocity_Kp,Velocity_Ki,Turn_Kp,Turn_Kd; //引入立直环、速度环、转向环 //Introduce vertical rings, speed rings, and steering rings
void Set_PID(void)
{
	if(mode == Weight_M || mode == K210_Follow) //负重 Load bearing
	{

		Balance_Kp =9600;
		Balance_Kd =75 ;
		Velocity_Kp=7000;
	  Velocity_Ki=35;
	  Turn_Kp=1400;
		Turn_Kd=20;

	}
	else if(mode == ElE_Mode)//电磁 electromagnetism
	{
		Balance_Kp =9900;
		Balance_Kd =72 ;

		Velocity_Kp=7000;
		Velocity_Ki=35;


		Turn_Kp=2500;
		Turn_Kd=20;
	}
	else if(mode == K210_Line)
	{
		Balance_Kp =12000;
		Balance_Kd =72 ;

		Velocity_Kp=8000;
		Velocity_Ki=40;

		Turn_Kp=2500;
		Turn_Kd=20;

	}

	else if(mode == LiDar_Line || mode == LiDar_wall_Line)
	{
		Balance_Kp =10200;
		Balance_Kd =75 ;

		Velocity_Kp =9000;
		Velocity_Ki =45;

		Turn_Kp=2500;
		Turn_Kd=20;

	}
	else if(mode == Normal || mode == PS2_Control || mode == LiDar_Patrol)
	{
		// Was 9600 / 48 / 6200 / 31: too weak for the Jetson + camera on top (rocks
		// harder each swing and falls). Tuned in the sim (balance_sim.py --payload).
		// On the robot with the Jetson payload (2026-12-01) these, with the gyro
		// low-pass in Balance_PD() and MOTOR_IGNORE_PULSE 1300, stand still and
		// recover from pushes. The 8-19 Hz shakes on the way there came from
		// MOTOR_IGNORE_PULSE 1400, not these gains (docs/2026-12-01-balance-sim-to-real.md).
		Balance_Kp =27000;
		Balance_Kd =150 ;

		Velocity_Kp =13000;
		Velocity_Ki =65;

		Turn_Kp =1700;
		Turn_Kd =20;
	}

}

