#include "bsp.h"
#include "intsever.h"

void bsp_init(void)
{
	HAL_NVIC_DisableIRQ(EXTI15_10_IRQn); //关闭外部中断完全初始化 Close external interrupt and fully initialize

	delay_init(); //释放SysTick，使用DWT作为HAL库时钟 ，不然进不去while循环 Release SysTick and use DWT as the HAL library clock, otherwise it cannot enter the while loop
 
	init_led_gpio();//关灯 close led
	init_beep();//蜂鸣器关掉 close beep

	Motor_start();//启动电机定时器 Start motor timer

	Encoder_Init_TIM3();            //启动电机编码器3 Starting motor encoder 3
	Encoder_Init_TIM4();            //启动电机编码器4 Starting motor encoder 4
	
	HAL_Delay(300);
	
	MPU6050_initialize();						//陀螺仪量程初始化 Gyroscope range initialization
	DMP_Init();                     //DMP初始化 DMP initialization
	
	OLED_I2C_Init();							//oled初始化 OLED initialization

	Battery_init();									//电池电量检测初始化 Initialization of battery level detection


}





//根据模式选择进行模块的初始化 //Initialize modules based on mode selection
void bsp_mode_init(void)
{
	if(mode == Normal || mode == Weight_M)
	{
		bluetooth_init();//打开蓝牙	 Turn on Bluetooth
		USART1_Command_Init(); // same remote-control commands over the USB-C cable
		ultrasonic_init();	    //超声波初始化 Ultrasonic initialization
	}
	else if(mode == U_Avoid || mode == U_Follow)
	{
		ultrasonic_init();    //超声波初始化 Ultrasonic initialization
	}
	else if(mode == PS2_Control)
	{
		PS2_Init();//手柄初始化 Controller initialization
		PS2_SetInit();
	}
	else if(mode == Line_Track || mode == Diff_Line_track)
	{
		irtracking_init(); //红外巡线 Infrared patrol line
	}
	else if(mode == CCD_Mode)
	{
		ccd_Init();//CCD巡线 ccd patrol line
	}
	else if(mode == ElE_Mode)
	{
		ele_Init(); //电磁巡线 patrol line
	}
	else if((mode == K210_QR) || (mode == K210_Line) || (mode == K210_Follow)|| (mode == K210_SelfLearn)|| (mode == K210_mnist))
	{
		USART2_init();						//k210接口   k210 interface  115200
	}
	else if((mode == LiDar_avoid) || (mode == LiDar_Follow) || (mode == LiDar_aralm)|| (mode == LiDar_Patrol)|| (mode == LiDar_Line)||(mode == LiDar_wall_Line))
	{
		Lidar_init();						//雷达初始化   Radar initialization   230400
	}

	if(mode < LiDar_avoid || mode > LiDar_wall_Line )//只要模式不是雷达模式，以下都可以启动 As long as the mode is not radar mode, the following can be activated
	{
		TIM6_Init();									//LED闪烁、电压检测服务函数 LED flashing, voltage detection service function
	}
	else
	{
		LED = 1; //有关雷达模式蓝灯常亮 Regarding the radar mode, the blue light is always on
		Stop_Lidar();
		delay_ms(200);
		Start_Lidar();
	}

}
