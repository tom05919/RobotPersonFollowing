#include "app.h"

extern u8 newLineReceived;//蓝牙接收 Bluetooth reception
extern u8 g_lidar_go_flag;
extern char showbuf[20];
extern u8 bulettohflag;

void app_user(void)
{
	if(mode >= LiDar_avoid)//开启雷达模式 接收的数据 Activate radar mode to receive data
	{
			if(lidar_new_pack == 1)  //放在这解算雷达数据,不可在中断解算 Put it here to solve radar data, do not interrupt the calculation
			{
				lidar_new_pack = 0;
				Deal_lidardata();
			}
	}


	if(mode == Normal || mode == Weight_M)//正常模式、负重模式 /Normal mode, load mode
	{
		if (newLineReceived) //蓝牙遥控服务 Bluetooth remote control service
		{
			ProtocolCpyData();
			Protocol();
		}
		if(bulettohflag == 1)
		{
			bulettohflag = 0;
			SendAutoUp();//蓝牙自动上报数据 Bluetooth automatically reports data
		}
		sprintf(showbuf,"dis =%ld mm   ",g_distance);
		OLED_Draw_Line(showbuf, 3, false, true);
	}

	else if(mode == U_Avoid) //避障模式 Obstacle avoidance mode
	{
		APP_avoid();
	}

	else if(mode == PS2_Control) //PS2控制模式 PS2 control mode
	{
		sprintf(showbuf,"speed = %d  ",speed_flag);
		OLED_Draw_Line(showbuf, 3, false, true);
		PS2_Contorl_Car(); //此版本放在这即可 This version can be placed here
	}

	else if(mode == Line_Track || mode == Diff_Line_track) //4路巡线模式 4-way patrol mode
	{
		sprintf(showbuf,"x1 = %d  x2 = %d    ",IN_X1,IN_X2);
		OLED_Draw_Line(showbuf, 2, false, true);
		sprintf(showbuf,"x3 = %d  x4 = %d    ",IN_X3,IN_X4);
		OLED_Draw_Line(showbuf, 3, false, true);
	}

	else if(mode == CCD_Mode) //CCD巡线模式 CCD patrol mode
	{
		OLED_Show_CCD_Image(CCDShowBuf);//CCD显示 CCD display
	}

	else if(mode == ElE_Mode) //电磁巡线模式 Electromagnetic patrol mode
	{
		EleDataDeal();//显示结果 Display results
	}

	else if(mode == K210_QR) //识别二维码模式 Identify QR code patterns
	{
		Change_state_QR();//识别 distinguish
	}
	else if(mode == K210_SelfLearn) //自主学习模式 Self directed learning mode
	{
		Change_state_self();
	}
	else if(mode == K210_mnist) //识别数字模式 Identify numerical patterns
	{
		Change_state_minst();
	}
	else if(mode == LiDar_avoid)//雷达避障模式 Radar obstacle avoidance mode
	{
		Car_Avoid();//避障 Obstacle avoidance
	}
	else if(mode == LiDar_Follow)//雷达跟随模式 Radar Follow Mode
	{
		Car_Follow();//跟随  //Follow me
	}
	else if(mode == LiDar_aralm)//雷达警卫模式 Radar security mode
	{
		Car_Alarm();//警卫 //Security Guard
	}
	else if(mode == LiDar_Patrol)//雷达巡逻模式 Radar patrol mode
	{
		Car_Patrol();//巡逻  //Patrol
	}
	else if(mode == LiDar_Line)//雷达直线模式 Radar linear mode
	{
		if(g_lidar_go_flag == 1) //只操作一次 Operate only once
		{
			g_lidar_go_flag = 0;
			OLED_Draw_Line("start track!     ", 3, false, true);
		}
	}

}
