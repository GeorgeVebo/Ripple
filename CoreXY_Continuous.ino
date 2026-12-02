// Upload together with hand_gantry_continuous.py; old clients are incompatible.
// Manual reference: physically center before USB connection/reset. No homing.
#include <Servo.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

const byte A_PUL=2, B_PUL=3, A_DIR=5, B_DIR=6, SERVO_PIN=9;

const bool INVERT_A=false, INVERT_B=false;

const int OPEN_PULSE=115, CLOSE_PULSE=180; // Preserved angles (degrees)

const float BED_X_MM = 1500, BED_Y_MM = 1500, STEPS_PER_MM = 6.7546;

const float START_X_MM=BED_X_MM/2, START_Y_MM=BED_Y_MM/2;

const float MAX_SPEED_MM_S = 300;
const float MIN_SPEED_MM_S = 150;
const float ACCEL_MM_S2=200, TARGET_GAIN=3;

const unsigned long WATCHDOG_MS=700;

Servo motor;
long posA=0,posB=0;

float tx=START_X_MM,ty=START_Y_MM,vx=0,vy=0,phaseA=0,phaseB=0;

bool servoOpen=false, active=false, fault=false;

unsigned long lastCommand=0,lastTick=0,lastReport=0;

char input[64]; byte used=0; bool overflow=false;

float xPosition(){return START_X_MM+((float)posA+posB)/(2*STEPS_PER_MM);}
float yPosition(){return START_Y_MM+((float)posA-posB)/(2*STEPS_PER_MM);}

void halt(){active=false;vx=vy=phaseA=phaseB=0;tx=xPosition();ty=yPosition();}
void report(){
  Serial.print("POS ");Serial.print(xPosition(),3);Serial.print(' ');
  Serial.print(yPosition(),3);Serial.print(' ');Serial.print(servoOpen?1:0);
  Serial.print(' ');Serial.print(active?1:0);Serial.print(' ');Serial.println(fault?1:0);
}

void config(){Serial.print("CFG ");Serial.print(BED_X_MM,3);Serial.print(' ');
 Serial.print(BED_Y_MM,3);Serial.print(' ');Serial.println(STEPS_PER_MM,4);
}

bool parseTarget(char* s,float &x,float &y){
 char *end;double a=strtod(s,&end);if(end==s)return false;
 s=end;double b=strtod(s,&end);if(end==s)return false;
 while(*end==' '||*end=='\t')end++;
 if(*end||!isfinite(a)||!isfinite(b))return false;
 x=a;y=b;return x>=0&&x<=BED_X_MM&&y>=0&&y<=BED_Y_MM;
}

void command(char* s){
 if(!strcmp(s,"Q")){config();return;}
 if(!strcmp(s,"S")){halt();return;}
 if(!strcmp(s,"L")){halt();servoOpen=false;motor.write(CLOSE_PULSE);return;}
 if(!strcmp(s,"H")){servoOpen=true;motor.write(OPEN_PULSE);return;}
 if(s[0]=='T'&&s[1]==' '){
  float x,y;
  if(!parseTarget(s+2,x,y)){halt();return;}   tx=x;ty=y;lastCommand=millis();active=true;
 }
}

void readCommands(){
 // Bounded RX work prevents an input flood starving the step scheduler.
 for(byte i=0;i<32&&Serial.available();i++){
  char c=Serial.read();
  if(c=='\n'||c=='\r'){
   if(overflow)halt();else if(used){input[used]=0;command(input);}
   used=0;overflow=false;
  }else if(!overflow){if(used<sizeof(input)-1)input[used++]=c;else overflow=true;}
 }
}

bool allowed(long a,long b){
 float x=START_X_MM+((float)a+b)/(2*STEPS_PER_MM);
 float y=START_Y_MM+((float)a-b)/(2*STEPS_PER_MM);
 return x>=0&&x<=BED_X_MM&&y>=0&&y<=BED_Y_MM;
}

void tick(float dt){
  if(!active)return;
  float dx=tx-xPosition(),dy=ty-yPosition(),distance=sqrt(dx*dx+dy*dy);

  // The mechanism is quantized; a sub-step capture radius prevents hunting.
  if(distance<=0.30f&&sqrt(vx*vx+vy*vy)<1.0f){halt();return;}

  float trackingSpeed = fmax(
    MIN_SPEED_MM_S,
    TARGET_GAIN * distance
  );

  float brakingSpeed = sqrt(2 * ACCEL_MM_S2 * distance);

  float speed = fmin(
    MAX_SPEED_MM_S,
    fmin(trackingSpeed, brakingSpeed)
  );

  float wantX=distance>0?speed*dx/distance:0, wantY=distance>0?speed*dy/distance:0;
  float ax=wantX-vx,ay=wantY-vy,change=sqrt(ax*ax+ay*ay),limit=ACCEL_MM_S2*dt;
  if(change>limit){ax*=limit/change;ay*=limit/change;}

  vx+=ax;vy+=ay;
  phaseA+=(vx+vy)*STEPS_PER_MM*dt;
  phaseB+=(vx-vy)*STEPS_PER_MM*dt;

  int sa=phaseA>=1?1:(phaseA<=-1?-1:0);
  int sb=phaseB>=1?1:(phaseB<=-1?-1:0);
  if(!sa&&!sb)return;

  // Check every emitted pulse endpoint, even while braking/reversing.
  if(!allowed(posA+sa,posB+sb)){halt();fault=true;return;}
  if(sa)digitalWrite(A_DIR,((sa>0)^INVERT_A)?HIGH:LOW);
  if(sb)digitalWrite(B_DIR,((sb>0)^INVERT_B)?HIGH:LOW);
  delayMicroseconds(20);

  if(sa)digitalWrite(A_PUL,LOW);
  if(sb)digitalWrite(B_PUL,LOW);
  delayMicroseconds(20);

  if(sa){digitalWrite(A_PUL,HIGH);posA+=sa;phaseA-=sa;}
  if(sb){digitalWrite(B_PUL,HIGH);posB+=sb;phaseB-=sb;}
}

void setup(){
 digitalWrite(A_PUL,HIGH);digitalWrite(B_PUL,HIGH);
 pinMode(A_PUL,OUTPUT);pinMode(B_PUL,OUTPUT);pinMode(A_DIR,OUTPUT);pinMode(B_DIR,OUTPUT);
 motor.attach(SERVO_PIN);motor.write(CLOSE_PULSE);
 Serial.begin(115200);lastTick=micros();
}

void loop(){
 readCommands();
 if(active&&(unsigned long)(millis()-lastCommand)>WATCHDOG_MS)halt();
 unsigned long now=micros(),elapsed=now-lastTick;
 if(elapsed>=1000){
  lastTick=now;
  // Never catch up with a burst after a delayed scheduler iteration.
  if(elapsed>20000){halt();fault=true;}else tick(elapsed*0.000001f);
 }
 // ~5 reports/sec. Never wait for UART buffer space in the motion loop.
 if((unsigned long)(millis()-lastReport)>=200&&Serial.availableForWrite()>=58){
  lastReport=millis();report();
 }
}
