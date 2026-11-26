#include <bsp_usart.h>

extern UART_HandleTypeDef huart1;
uint8_t RxTemp = 0;
#define USART_DEBUG huart1

#ifdef __GNUC__
#define PUTCHAR_PROTOTYPE int __io_putchar(int ch)
#else
#define PUTCHAR_PROTOTYPE int fputc(int ch, FILE *f)
#endif

PUTCHAR_PROTOTYPE
{
  HAL_UART_Transmit(&USART_DEBUG, (uint8_t *)&ch, 1, 0xFFFF); // Blocking mode printing, serial port x 阻塞方式打印,串口x
  return ch;
}

/**
 * @brief USART1 Initialization Function
 * @param None
 * @retval None
 */
//void USART1_UART_Init(void)
//{
//	//配置不配中断,不需要此串口中断 Configuration does not match interruption, this serial port interruption is not required
////  // Start receiving interrupt 启动接收中断
////  HAL_UART_Receive_IT(&huart1, (uint8_t *)&RxTemp, 1);
//}

/* USB-C serial (USART1) command input.
 * Bytes received here go into the same "$...#" packet parser the Bluetooth
 * app uses (deal_bluetooth), so the BalanceBot protocol works over the cable,
 * e.g. "$1,0,0,0,0,0,0,0,0,0#" = forward, "$0,0,0,0,0,0,0,0,0,0#" = stop.
 * Same IRQ priority as UART5 (Bluetooth) so the two can't interrupt each
 * other while filling the shared packet buffer. */
void USART1_Command_Init(void)
{
  HAL_NVIC_SetPriority(USART1_IRQn, 0, 0);
  HAL_NVIC_EnableIRQ(USART1_IRQn);
  HAL_UART_Receive_IT(&huart1, (uint8_t *)&RxTemp, 1);
}

void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
  if (huart == &huart1)
  {
    deal_usb(RxTemp);   // own packet buffer, so it can't mix with Bluetooth's
    HAL_UART_Receive_IT(&huart1, (uint8_t *)&RxTemp, 1);  // re-arm for next byte
  }
}

/* On a UART error (e.g. overrun) HAL aborts reception; restart it. */
void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart)
{
  if (huart == &huart1)
  {
    HAL_UART_Receive_IT(&huart1, (uint8_t *)&RxTemp, 1);
  }
}

/* Send bytes on USART1 by interrupt, without waiting. Safe to call from the
 * 5 ms control loop. Returns 0 (and sends nothing) if the previous send is
 * still going out. Sending and receiving don't block each other in this HAL. */
uint8_t USART1_Send_Nonblocking(const char *data, uint16_t len)
{
  static char tx_buf[128];  // must stay valid until the interrupt has sent it
  if (huart1.gState != HAL_UART_STATE_READY || len > sizeof(tx_buf))
    return 0;
  memcpy(tx_buf, data, len);
  return HAL_UART_Transmit_IT(&huart1, (uint8_t *)tx_buf, len) == HAL_OK;
}
